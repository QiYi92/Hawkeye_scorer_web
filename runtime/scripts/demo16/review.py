"""Match a confirmed pose to one clip-local track, then refine its score."""
from collections import Counter
from concurrent.futures import CancelledError, ProcessPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager, nullcontext
import logging
from multiprocessing import get_context
import signal

import numpy as np

from demo13.tracking import box_iou
from demo15.athlete import CandidateAssociator
from demo15.core import add_depth_features, estimate
from demo15.evidence import pack_instance, unpack_instance
from demo15.extraction import DetectionModels, EvidenceModels, observe_frames
from demo15.postprocess import analyze_modes, full_target

from .analysis import Landing
from .events import CONTACT_TOLERANCE
from .progress import frame_progress
from .profile import RunProfile
from .stream import read_images

LOG = logging.getLogger('demo16')
REVIEW_STAGES = ('锁定运动员轨迹', '单人落点分析', '触地与靶盘复核')
REVIEW_STAGE_KEYS = ('review_tracking', 'review_analysis', 'review_contact')


def _init_review_process(root, device, config, cancelled, progress, profile_output):
    global _worker_reviewer, _worker_cancelled
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    profile = RunProfile(profile_output, 'pose', device, 1) if profile_output is not None else None
    _worker_reviewer = ClipReviewer(root, device, config, profile, progress=progress)
    _worker_cancelled = cancelled


def _review_clip(clip):
    profile = _worker_reviewer.profile
    if profile is not None:
        profile.stats.seconds.clear()
    landing = _worker_reviewer(clip, _worker_cancelled)
    return landing, dict(profile.stats.seconds) if profile is not None else {}


class ReviewProcess:
    """Keep the precision models in their own process and GPU context."""
    def __init__(self, root, device, config, profile, *, on_stage=None):
        self.profile = profile
        self.on_stage = on_stage
        context = get_context('spawn')
        self.cancelled = context.Event()
        self.progress = context.Array('i', [-1, 0, 0])
        self.executor = ProcessPoolExecutor(
            max_workers=1, mp_context=context, initializer=_init_review_process,
            initargs=(root, device, config, self.cancelled, self.progress,
                      profile.path.parent if profile is not None else None))

    def __call__(self, clip, cancelled):
        check_cancelled(cancelled)
        self.progress[:] = (-1, 0, 0)
        LOG.info('开始复核落点与靶盘', extra={'terminal_message': True})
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
            landing, timings = future.result()
        LOG.info('片段复核完成' if landing is not None else '片段复核结束，保留片段待确认',
                 extra={'terminal_message': True})
        if self.profile is not None:
            for stage, seconds in timings.items():
                self.profile.stats.seconds[stage] += seconds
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


class ClipReviewer:
    def __init__(self, root, device, config, profile=None, *, progress=None):
        self.root = root
        self.device = device
        self.config = config
        self.profile = profile
        self.progress = progress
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

    def _detect(self, frames, cancelled):
        check_cancelled(cancelled)
        if self.detector is None:
            self.detector = DetectionModels(self.root, self.device)
        else:
            for tracker in getattr(self.detector.segmenter.model.predictor, 'trackers', ()):
                tracker.reset()
        associator = CandidateAssociator(frames[0].fps)
        detections = []
        with closing(read_images(frames)) as images, self._progress(0, len(frames)) as advance:
            for index, (ref, image) in enumerate(zip(frames, images, strict=True)):
                check_cancelled(cancelled)
                packed = [pack_instance(item, image) for item in self.detector.detect(image, index)]
                detections.append(associator.update(packed, index, ref.size))
                advance()
        return detections

    def __call__(self, clip, cancelled):
        frames = clip.frames
        origin = frames[0].time
        timestamps = [frame.time - origin for frame in frames]
        nearest = min(range(len(frames)), key=lambda i: abs(frames[i].time - clip.event.contact))
        confirmed = min(range(len(frames)), key=lambda i: abs(frames[i].time - clip.event.confirmed))
        with self._stage('clip_tracking'):
            detections = self._detect(frames, cancelled) if len(clip.anchors) >= 3 else [[] for _ in frames]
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
            with closing(read_images(frames)) as images, self._progress(1, len(frames)) as advance:
                def source():
                    for image, t, ref in zip(images, timestamps, frames, strict=True):
                        check_cancelled(cancelled)
                        yield image, t, ref.timestamp_source
                times = dict(scene=0., ring_preview=0., parts=0., observation_recovery=0., depth=0.)
                scene, tracks, _, depths, exclusions, grounds, _ = observe_frames(
                    source(), detections, {key: sequence}, frames[0].size, self.models, times,
                    ['pose_landing'] * len(frames), frame_done=advance)
            add_depth_features(scene, np.asarray(depths, np.float32), np.asarray(exclusions), np.asarray(grounds))
        rows = tracks[key]

        def frame_at(index):
            check_cancelled(cancelled)
            with closing(read_images([frames[index]])) as images:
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
