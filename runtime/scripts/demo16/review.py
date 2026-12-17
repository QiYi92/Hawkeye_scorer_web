"""Match a confirmed pose to one clip-local track, then refine its score."""
from collections import Counter, deque
from concurrent.futures import CancelledError, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager, nullcontext
from itertools import batched
import logging
from multiprocessing import get_context
import signal
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil

from demo13.tracking import box_iou
from demo15.athlete import CandidateAssociator
from demo15.core import aligned_depth, add_depth_features, estimate
from demo15.evidence import athlete_crop, pack_instance, unpack_instance
from demo15.extraction import DetectionModels, EvidenceModels, observe_frames, predict_depth
from demo15.extraction import SceneTracker, prepare_scene, scene_masks
from demo15.postprocess import analyze_modes, full_target

from .analysis import Landing
from .events import CONTACT_TOLERANCE, ReviewMemoryError
from .progress import frame_progress
from .profile import RunProfile
from .stream import read_images

LOG = logging.getLogger('demo16')
REVIEW_STAGES = ('锁定运动员轨迹', '单人落点分析', '触地与靶盘复核')
REVIEW_STAGE_KEYS = ('review_tracking', 'review_analysis', 'review_contact')


def _init_review_process(root, device, config, cancelled, progress, profile_output, cache_bytes,
                         schp_batch, verify_batch, batches, resolution, scene_workers, depth_device):
    global _worker_reviewer, _worker_cancelled
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if scene_workers:
        import cv2
        cv2.setNumThreads(1)
    profile = RunProfile(profile_output, 'pose', device, schp_batch) if profile_output is not None else None
    _worker_reviewer = ClipReviewer(root, device, config, profile, progress=progress, cache_bytes=cache_bytes,
                                    schp_batch=schp_batch, verify_batch=verify_batch, batches=batches, resolution=resolution,
                                    scene_workers=scene_workers, depth_device=depth_device)
    _worker_cancelled = cancelled


def _preload_models():
    reviewer = _worker_reviewer
    check_cancelled(_worker_cancelled)
    reviewer.detector = DetectionModels(reviewer.root, reviewer.device)
    check_cancelled(_worker_cancelled)
    reviewer.models = EvidenceModels(reviewer.root, reviewer.device)


def _review_clip(clip):
    import torch
    reviewer = _worker_reviewer
    profile = reviewer.profile
    started = perf_counter()
    gpu = str(reviewer.device).startswith('cuda')
    if gpu and profile:
        torch.cuda.reset_peak_memory_stats(reviewer.device)
    if profile is not None:
        profile.stats.seconds.clear()
        profile.stats.calls.clear()
    try:
        landing = reviewer(clip, _worker_cancelled)
    except torch.OutOfMemoryError as error:
        raise ReviewMemoryError(str(error)) from error
    summary = dict(device=reviewer.device, depth_device=reviewer.depth_device, scene_workers=reviewer.scene_workers, seconds=perf_counter() - started, size=clip.frames[0].size,
                   batches=[reviewer.seg_batch, reviewer.depth_batch, reviewer.schp_batch])
    if gpu and profile:
        summary['peak_bytes'] = torch.cuda.max_memory_reserved(reviewer.device)
        free, total = torch.cuda.mem_get_info(reviewer.device)
        summary['headroom'] = free / total
    return (landing, dict(profile.stats.seconds) if profile else {},
            dict(profile.stats.calls) if profile else {}, summary)


class ReviewProcess:
    """Keep the precision models in their own process and GPU context."""
    def __init__(self, root, device, config, profile, *, on_stage=None, cache_bytes=0,
                 schp_batch=1, verify_batch=False, cancelled=None, batches=(1, 1, 2), resolution=None,
                 scene_workers=0, depth_device=None):
        self.profile = profile
        self.on_stage = on_stage
        self.device = device
        self.preload_future = None
        context = get_context('spawn')
        self.cancelled = context.Event() if cancelled is None else cancelled
        self.progress = context.Array('i', [-1, 0, 0])
        self.executor = ProcessPoolExecutor(
            max_workers=1, mp_context=context, initializer=_init_review_process,
            initargs=(root, device, config, self.cancelled, self.progress,
                      profile.path.parent if profile is not None else None, cache_bytes, schp_batch, verify_batch, batches, resolution,
                      scene_workers, depth_device))

    def preload(self):
        if self.preload_future is None:
            self.preload_started = perf_counter()
            self.preload_future = self.executor.submit(_preload_models)
            self.preload_future.add_done_callback(self._preloaded)

    def _preloaded(self, future):
        elapsed = perf_counter() - self.preload_started
        if self.profile is not None:
            self.profile.add_times({'review_init': elapsed})
        if not future.cancelled() and future.exception() is not None and not self.cancelled.is_set():
            LOG.warning('复核预加载失败，首个片段将按需加载：%s', future.exception())
        elif not future.cancelled() and not self.cancelled.is_set():
            LOG.info('复核模型已加载（%s），耗时 %.2f 秒', self.device, elapsed,
                     extra={'terminal_message': True})

    def __call__(self, clip, cancelled):
        check_cancelled(cancelled)
        self.progress[:] = (-1, 0, 0)
        LOG.info('开始复核落点与靶盘（%s）', self.device, extra={'terminal_message': True})
        if self.on_stage is not None:
            self.on_stage('review_waiting')
        future = self.executor.submit(_review_clip, clip)
        stage = -1
        with ExitStack() as stack:
            while not wait([future], timeout=.2).done:
                current, total, count = self.progress[:]
                if current != stage:
                    stack.close()
                    stage = current
                    label = REVIEW_STAGES[stage]
                    LOG.info('片段复核：%s（%d 帧）', label, total, extra={'terminal_message': True})
                    bars = stack.enter_context(frame_progress('片段复核', {label: total}))
                    bar = bars[label]
                if stage >= 0:
                    bar.update(count - bar.n)
                    if self.on_stage is not None:
                        self.on_stage(REVIEW_STAGE_KEYS[stage], count, total)
            try:
                landing, timings, calls, summary = future.result()
            except ReviewMemoryError:
                # Retire this process so its CUDA allocations do not starve pose inference.
                self.close()
                raise
        LOG.info('片段复核完成' if landing is not None else '片段复核结束，保留片段待确认',
                 extra={'terminal_message': True})
        if self.profile is not None:
            self.profile.add_times(timings, calls=calls)
            summary.update(seconds_by_stage=timings, calls=calls)
            with self.profile.lock:
                self.profile.reviews.append(summary)
        if self.on_stage:
            self.on_stage('review_metrics', summary, 0)
        return landing

    def close(self):
        self.executor.shutdown(cancel_futures=True)


def match_athlete(clip, detections):
    matches = Counter()
    near_contact = set()
    for frame, items in zip(clip.frames, detections, strict=True):
        anchor = clip.anchors.get(frame)
        if anchor is None:
            continue
        anchor = np.asarray(anchor)
        for item in items:
            if box_iou(anchor, np.asarray(item['bbox'])) >= .5:
                key = item['candidate_id']
                matches[key] += 1
                if abs(frame.time - clip.event.contact) <= .25 + 1e-8:
                    near_contact.add(key)
    ranked = matches.most_common(2)
    if ranked:
        key, votes = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0
        if (key in near_contact and votes >= 3 and votes / len(clip.anchors) >= .60
                and (votes - runner_up) / len(clip.anchors) >= .15):
            return key
    return None


def check_cancelled(cancelled):
    if cancelled.is_set():
        raise CancelledError()


class TimedParser:
    def __init__(self, parser, measure):
        self.parser = parser
        self.measure = measure

    def parse(self, crop):
        with self.measure('parts_batch', 1):
            return self.parser.parse(crop)


class ClipReviewer:
    def __init__(self, root, device, config, profile=None, *, progress=None, cache_bytes=0,
                 schp_batch=1, verify_batch=False, batches=(1, 1, 2), resolution=None,
                 scene_workers=0, depth_device=None):
        self.root = root
        self.device = device
        self.config = config
        self.profile = profile
        self.progress = progress
        self.cache_bytes = cache_bytes
        self.schp_batch = schp_batch
        self.verify_batch = verify_batch
        self.seg_batch, self.depth_batch, self.prefetch = batches
        self.resolution = resolution
        self.scene_workers = scene_workers
        self.depth_device = depth_device or device
        self.detector = None
        self.models = None

    def _stage(self, name):
        return self.profile.stage(name) if self.profile is not None else nullcontext()

    @contextmanager
    def _progress(self, stage, total):
        if self.progress is None:
            label = REVIEW_STAGES[stage]
            with frame_progress('片段复核', {label: total}) as bars:
                yield bars[label].update
            return
        self.progress[:] = (stage, total, 0)

        def advance():
            with self.progress.get_lock():
                self.progress[2] += 1

        yield advance

    def _detect(self, frames, cancelled, cache):
        check_cancelled(cancelled)
        if self.detector is None:
            self.detector = DetectionModels(self.root, self.device)
        else:
            for tracker in getattr(self.detector.segmenter.model.predictor, 'trackers', ()):
                tracker.reset()
        associator = CandidateAssociator(frames[0].fps)
        detections = []
        remaining_bytes = self.cache_bytes
        with closing(read_images(frames, profile=self.profile)) as images, self._progress(0, len(frames)) as advance:
            for group in batched(zip(frames, images, strict=True), self.seg_batch):
                check_cancelled(cancelled)
                batch = [image for _, image in group]
                start = len(detections)
                if psutil.virtual_memory().available < 2 * 1024**3:
                    cache.clear()
                    remaining_bytes = 0
                with self._measure('seg', len(batch)):
                    if len(batch) > 1 and all(im.shape == batch[0].shape for im in batch):
                        results = self.detector.detect_batch(batch, start)
                    else:
                        results = [self.detector.detect(im, start + i) for i, im in enumerate(batch)]
                for (ref, image), instances in zip(group, results, strict=True):
                    index = len(detections)
                    if len(cache) == index and remaining_bytes >= image.nbytes:
                        cache.append(image)
                        remaining_bytes -= image.nbytes
                    with self._stage('review_association'):
                        packed = [pack_instance(item, image) for item in instances]
                        detections.append(associator.update(packed, index, ref.size))
                    advance()
        if self.profile:
            self.profile.add_times({}, calls={'cache_hits': len(cache), 'cache_requests': len(frames)})
        return detections

    @contextmanager
    def _measure(self, name, count, device=None):
        if self.profile is None:
            yield
            return
        tic = perf_counter()
        device = device or self.device
        gpu = str(device).startswith('cuda')
        if gpu:
            import torch
            stream = torch.cuda.current_stream(device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(stream)
        yield
        times = {'review_' + name: perf_counter() - tic}
        if gpu:
            end.record(stream)
            end.synchronize()
            times[name + '_cuda'] = start.elapsed_time(end) / 1000
        self.profile.add_times(times, calls={name + '_batches': 1, name + '_samples': count,
                                             f'{name}_batch_{count}': 1})

    def _depth(self, group, cancelled):
        check_cancelled(cancelled)
        images = [item[0] for item in group]
        import torch
        device = self.depth_device
        scope = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
        with scope, self._measure('depth_forward', len(group), device):
            results = self.models.depth.predict(images, batch=len(images), imgsz=768,
                                                device=device, verbose=False)
            maps = []
            for image, result in zip(images, results, strict=True):
                if getattr(result, 'depth', None) is None:
                    raise RuntimeError('深度模型缺少输出')
                maps.append(aligned_depth(result.depth.data.cpu().numpy(), image.shape[:2]))
            return maps

    def _scene_source(self, stack, source, detections, size, cancelled):
        tracker = SceneTracker(size)
        cache_size = tuple(max(32, round(n * (320 / max(size)))) for n in size)
        workers = stack.enter_context(ThreadPoolExecutor(self.scene_workers, thread_name_prefix='scene'))
        ordered = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix='camera'))
        futures = {}

        def prepare(index, frame):
            check_cancelled(cancelled)
            with self._stage('scene_prepare'):
                data = prepare_scene(frame, detections[index], tracker.target_size)
                return data, scene_masks(frame, data[3], data[0], cache_size)

        def track(index, frame, timestamp, ready):
            data, masks = ready.result()
            check_cancelled(cancelled)
            with self._stage('scene_tracking'):
                return tracker.update(index, frame, timestamp, data), masks

        def fetch(index):
            with self._stage('scene_wait'):
                return futures.pop(index).result()

        def generate():
            items = iter(enumerate(source))
            pending = deque()
            while True:
                limit = self.scene_workers * 2 if psutil.virtual_memory().available >= 2 * 1024**3 else 1
                while len(pending) < limit:
                    item = next(items, None)
                    if item is None:
                        break
                    index, sample = item
                    frame, timestamp, _ = sample
                    ready = workers.submit(prepare, index, frame)
                    futures[index] = ordered.submit(track, index, frame, timestamp, ready)
                    pending.append(sample)
                if not pending:
                    return
                yield pending.popleft()

        return generate(), fetch

    def _prefetch_depth(self, source, pool, available, cancelled):
        groups = iter(batched(source, self.depth_batch))
        pending = deque()
        index = 0
        while True:
            limit = self.prefetch if psutil.virtual_memory().available >= 2 * 1024**3 else 1
            while len(pending) < limit:
                group = next(groups, None)
                if group is None:
                    break
                pending.append((group, pool.submit(self._depth, group, cancelled)))
            if not pending:
                return
            group, future = pending.popleft()
            with self._stage('depth_wait'):
                maps = future.result()
            for item, depth in zip(group, maps, strict=True):
                check_cancelled(cancelled)
                available[index] = depth
                index += 1
                yield item

    def _prefetch_parts(self, source, sequence, key, crop_labels, cancelled):
        parser = self.models.parser
        for group in batched(enumerate(source), self.schp_batch):
            check_cancelled(cancelled)
            indices, crops = [], []
            for index, (frame, _, _) in group:
                item = sequence[index]
                if item is not None:
                    _, (x1, y1, x2, y2) = athlete_crop(frame, unpack_instance(item, 1))
                    indices.append(index)
                    crops.append(frame[y1:y2, x1:x2])
            if len(crops) > 1:
                labels = None
                try:
                    with self._measure('parts_batch', len(crops)):
                        labels = parser.parse_batch(crops)
                        if len(labels) != len(crops):
                            raise ValueError('人体解析输出数量与输入不一致')
                except parser.torch.OutOfMemoryError:
                    if self.verify_batch or self.schp_batch > 2:
                        raise
                    LOG.warning('SCHP 批量复核显存不足，该片段剩余帧恢复单样本解析')
                if labels is None:
                    if self.profile is not None:
                        self.profile.add_times({}, calls={'review_schp_batch_fallback': 1})
                    yield from (frame for _, frame in group)
                    yield from source
                    return
                if self.profile is not None:
                    self.profile.add_times(getattr(parser, 'batch_times', {}),
                                           calls={'review_schp_batches': 1, 'review_schp_batch_crops': len(crops)})
                if self.verify_batch:
                    with self._stage('review_parts_batch_verify'):
                        for index, crop, label in zip(indices, crops, labels, strict=True):
                            check_cancelled(cancelled)
                            if not np.array_equal(label, parser.parse(crop)):
                                raise RuntimeError(f'SCHP 批量标签与单样本不一致（片段第 {index + 1} 帧）')
                for index, label in zip(indices, labels, strict=True):
                    crop_labels[index, key] = label
            for _, frame in group:
                yield frame

    def __call__(self, clip, cancelled):
        import torch
        if self.depth_device != self.device:
            free, total = torch.cuda.mem_get_info(self.depth_device)
            if free < max(total * .25, 2 * 1024**3):
                self.depth_device = self.device
                self.models = None
                LOG.warning('姿态卡显存余量不足，改用主卡估计深度')
        if self.resolution and any(ref.size != self.resolution for ref in clip.frames):
            self.seg_batch = self.depth_batch = self.schp_batch = 1
            self.scene_workers = 0
            if self.depth_device != self.device:
                self.depth_device = self.device
                self.models = None
        while True:
            try:
                if max(self.seg_batch, self.depth_batch, self.schp_batch) > 1 and str(self.device).startswith('cuda'):
                    free, total = torch.cuda.mem_get_info(self.device)
                    if free < total * .2:
                        raise torch.OutOfMemoryError('保留 20% 显存余量')
                return self._run_clip(clip, cancelled)
            except (RuntimeError, ValueError, MemoryError) as error:
                sizes = (self.seg_batch, self.depth_batch, self.schp_batch)
                if self.verify_batch or (max(sizes) == 1 and not self.scene_workers and self.depth_device == self.device):
                    raise
                oom = isinstance(error, (torch.OutOfMemoryError, MemoryError))
                reduced = tuple(max(1, n // 2) for n in sizes) if oom else (1, 1, 1)
                LOG.warning('复核批处理失败，重置跟踪并从片段起点重试 %s：%s', reduced, error)
            self.seg_batch, self.depth_batch, self.schp_batch = reduced
            self.depth_device = self.device
            self.scene_workers = 0
            self.detector = self.models = None
            if self.profile:
                self.profile.add_times({}, calls={'batch_retries': 1})
            if str(self.device).startswith('cuda'):
                torch.cuda.empty_cache()
            check_cancelled(cancelled)

    def _run_clip(self, clip, cancelled):
        frames = clip.frames
        origin = frames[0].time
        timestamps = [frame.time - origin for frame in frames]
        nearest = min(range(len(frames)), key=lambda i: abs(frames[i].time - clip.event.contact))
        confirmed = min(range(len(frames)), key=lambda i: abs(frames[i].time - clip.event.confirmed))
        cache = []
        with self._stage('clip_tracking'):
            detections = self._detect(frames, cancelled, cache) if len(clip.anchors) >= 3 else [[] for _ in frames]
            key = match_athlete(clip, detections)
        if key is None:
            LOG.info('触地 %.3f 秒的片段无法唯一匹配运动员，保留视频供复核', clip.event.contact)
            rows = [dict(frame_id=i, timestamp=t, feet=[]) for i, t in enumerate(timestamps)]
            result = self._pose_result(rows, nearest, confirmed, point=None)
            return Landing(frames, rows, result, origin, clip.event.track, clip_start=origin)

        sequence = [next((item for item in items if item['candidate_id'] == key), None) for items in detections]
        with self._stage('clip_evidence'):
            check_cancelled(cancelled)
            if self.models is None:
                self.models = EvidenceModels(self.root, self.device)
            uncached = frames[len(cache):]
            with ExitStack() as stack:
                images = stack.enter_context(closing(read_images(uncached, profile=self.profile)))
                advance = stack.enter_context(self._progress(1, len(frames)))
                def source():
                    for index, (t, ref) in enumerate(zip(timestamps, frames, strict=True)):
                        check_cancelled(cancelled)
                        image = cache[index] if index < len(cache) else next(images)
                        yield image, t, ref.timestamp_source
                source_frames = source()
                prepared_at = None
                if self.scene_workers:
                    source_frames, prepared_at = self._scene_source(
                        stack, source_frames, detections, frames[0].size, cancelled)

                def scalar_depth(index, frame):
                    with self._measure('depth_forward', 1):
                        return predict_depth(self.models.depth, frame, self.device, frame.shape[:2])

                depth_at = scalar_depth if self.profile else None
                if self.depth_batch > 1 or self.depth_device != self.device:
                    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix='depth'))
                    available = {}
                    source_frames = self._prefetch_depth(source_frames, pool, available, cancelled)
                    def depth_at(index, frame):
                        return available.pop(index)
                crop_labels = None
                if self.schp_batch > 1:
                    crop_labels = {}
                    source_frames = self._prefetch_parts(source_frames, sequence, key, crop_labels, cancelled)
                times = dict(scene=0., ring_preview=0., parts=0., observation_recovery=0., depth=0.)
                models = self.models
                if self.profile:
                    models = SimpleNamespace(depth=models.depth, device=models.device,
                                             parser=TimedParser(models.parser, self._measure))
                scene, tracks, _, depths, exclusions, grounds, _ = observe_frames(
                    source_frames, detections, {key: sequence}, frames[0].size, models, times,
                    ['pose_landing'] * len(frames), frame_done=advance, coarse_crop_labels=crop_labels,
                    depth_at=depth_at, prepared_at=prepared_at)
            if self.profile is not None:
                self.profile.add_times({f'review_{stage}': seconds for stage, seconds in times.items()})
            with self._stage('review_depth_features'):
                add_depth_features(scene, np.asarray(depths, np.float32), np.asarray(exclusions), np.asarray(grounds))
        rows = tracks[key]

        def frame_at(index):
            check_cancelled(cancelled)
            if index < len(cache):
                return cache[index].copy()
            with closing(read_images([frames[index]], profile=self.profile)) as images:
                return next(images)

        def mask_at(index):
            item = sequence[index]
            return unpack_instance(item).mask if item is not None else None

        contact = clip.event.contact - origin
        with self._stage('clip_contact'), self._progress(2, 1) as advance:
            coarse = estimate(rows, 'fusion', self.config,
                              contact_window=(contact - CONTACT_TOLERANCE, contact + CONTACT_TOLERANCE))
            if coarse.get('event') is not None:
                results, rows, _, _ = analyze_modes(
                    None, rows, self.config, ('fusion',), None, self.root, self.device, shortcut=False,
                    frame_at=frame_at, mask_at=mask_at, parser=self.models.parser, estimates={'fusion': coarse})
                result = results['fusion']
            else:
                result = self._pose_result(rows, nearest, confirmed, clip.event.point)
                if clip.event.point is not None:
                    target = full_target(None, rows, nearest, frame_at=frame_at)
                    rows[nearest]['target']['ring_model'] = target.get('ring_model', {})
            result['configuration'] = self.config.to_dict()
            advance()
        return Landing(frames, rows, result, origin, clip.event.track, clip_start=origin)

    @staticmethod
    def _pose_result(rows, index, confirmed, point):
        row = rows[index]
        return dict(status='needs_review', mode='fusion', target_hit='unknown', point_precision='coarse',
                    failure_reason='运动员身份待复核' if point is None and 'target' not in row else '姿态触地候选',
                    event=dict(frame_id=index, confirmation_frame=confirmed, timestamp=row['timestamp'],
                               point_px=point, camera_transform=row.get('camera_transform'),
                               camera_segment=row.get('camera_segment'), point_source='pose_ankle_estimate'))
