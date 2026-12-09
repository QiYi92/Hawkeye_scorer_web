"""Track successive landings with Demo15's evidence and contact estimators."""
from collections import Counter, deque
from collections.abc import Sequence
from contextlib import closing, nullcontext
from dataclasses import dataclass
import logging

import numpy as np

from demo13.tracking import DescendingAthleteTrack
from demo15.athlete import CandidateAssociator, candidate_sequences, choose_landing_athlete, has_approach_geometry
from demo15.core import add_depth_features, apply_frame_depth, estimate, prepare_depth_features
from demo15.evidence import pack_instance, unpack_instance
from demo15.extraction import DetectionModels, EvidenceModels, observe_frames
from demo15.postprocess import analyze_modes

from .candidates import rank_candidates, review_in_order, shortlist
from .progress import frame_progress
from .scene import SceneStorageError, SceneStore
from .inference import EvidenceCache, FrameInference, InferenceStats
from .stream import VideoFrame, read_images

LOG = logging.getLogger('demo16')
BEFORE = 6.
AFTER = 4.
BATCH = 8.


@dataclass
class MotionHistory:
    first_time: float
    observations: deque
    last_descent: float | None = None


@dataclass
class PendingFrame:
    source: VideoFrame
    detections: list


@dataclass
class Landing:
    frames: Sequence[VideoFrame]
    rows: list[dict]
    result: dict
    approach_start: float
    candidate_id: int | None = None
    clip_start: float | None = None


class StreamAnalyzer:
    def __init__(self, root, device, config, publish, *, optimized=False, profile=None,
                 batch_size=1, verify_batch=False, delete_sources=True,
                 candidate_filter=False, scratch_dir=None):
        self.root = root
        self.device = device
        self.config = config
        self.publish = publish
        self.optimized = optimized
        self.profile = profile
        self.cache = EvidenceCache() if optimized else None
        self.stats = profile.stats if profile is not None else InferenceStats()
        self.batch_size = batch_size
        self.verify_batch = verify_batch
        self.delete_sources = delete_sources
        self.candidate_filter = candidate_filter
        self.scratch_dir = scratch_dir
        self.frames = []
        self.sources = deque()
        self.detector = None
        self.models = None
        self.associator = None
        self.consumed_until = None

    def _new_shot(self, frame):
        self.associator = CandidateAssociator(frame.fps)
        self.descent = DescendingAthleteTrack(fps=frame.fps)
        if self.detector is None:
            self.detector = DetectionModels(self.root, self.device)
        else:
            for tracker in getattr(self.detector.segmenter.model.predictor, 'trackers', ()):
                tracker.reset()
        self.motion = {}
        self.reported = set()
        self.next_index = 0
        self.consumed_until = frame.time

    def consume(self, segment):
        if self.profile is not None:
            self.profile.start()
        self.sources.append((segment[0].path, segment[-1].time))
        for frame, image in zip(segment, self._images(segment, 'decode_detection'), strict=True):
            if frame.discontinuity:
                self.finish_shot()
                with self._stage('detector_setup'):
                    self._new_shot(frame)
            if self.associator is None:
                raise RuntimeError('视频流缺少起始帧')
            with self._stage('detection'):
                self._detect(frame, image)
            if self.profile is not None:
                self.stats.calls['detection_frames'] += 1
            end = self.consumed_until + BATCH
            if frame.time >= end + AFTER:
                self._analyze(end)
                self.consumed_until = end
                self._prune(frame.time)
        self._release_sources()

    def _stage(self, key):
        return self.profile.stage(key) if self.profile is not None else nullcontext()

    def _images(self, frames, stage):
        with closing(read_images(frames)) as images:
            while True:
                with self._stage(stage):
                    image = next(images, None)
                if image is None:
                    return
                yield image

    def _detect(self, frame, image):
        index = self.next_index
        self.next_index += 1
        instances = self.detector.detect(image, index)
        packed = self.associator.update([pack_instance(item, image) for item in instances], index, frame.size)
        for item in packed:
            key = item['candidate_id']
            if key in self.reported:
                continue
            if key not in self.motion:
                self.motion[key] = MotionHistory(frame.time, deque(maxlen=max(12, round(frame.fps))))
            history = self.motion[key]
            history.observations.append((index, np.asarray(item['bbox']), item['confidence']))
            if self.descent.descent_score(history.observations, frame.size[1]) is not None:
                history.last_descent = frame.time
        # Expired identities stay in the current batch for post-contact review.
        self.frames.append(PendingFrame(frame, packed))

    def _analyze(self, end):
        if not self.frames:
            return
        frames = [item.source for item in self.frames]
        detections = [item.detections for item in self.frames]
        origin = frames[0].time
        timestamps = [frame.time - origin for frame in frames]
        candidates, _ = candidate_sequences(detections, [None]*len(frames), frames[0].size)
        # The single-athlete Demo15 entry chooses one strong descent globally.
        # A live shot can have multiple strong descents on distinct tracks.
        for key, history in self.motion.items():
            if key not in self.reported and history.last_descent is not None:
                label = f'person_{key}'
                if label not in candidates:
                    candidates[label] = [next((item for item in group if item['candidate_id'] == key), None)
                                         for group in detections]
        streams = {}
        for label, sequence in candidates.items():
            key = int(label.removeprefix('person_'))
            if key in self.reported:
                continue
            if has_approach_geometry(sequence, timestamps, self.consumed_until - origin, end - origin):
                streams[key] = sequence
        if not streams:
            return
        counters = Counter()
        candidates = None
        if self.candidate_filter:
            strong = {key for key, history in self.motion.items() if history.last_descent is not None}
            with self._stage('candidate_shortlist'):
                candidates = shortlist(streams, timestamps, self.consumed_until - origin - 1e-7,
                                       end - origin, self.config, strong)
            counters['excluded'] = len(streams) - len(candidates)
        if candidates is None or candidates:
            if self.models is None:
                with self._stage('evidence_setup'):
                    self.models = EvidenceModels(self.root, self.device)
            LOG.info('分析视频 %.1f–%.1f 秒（%d 帧，%d 条候选轨迹）',
                     frames[0].time, frames[-1].time, len(frames), len(streams))
        labels = {key: f'候选轨迹 {key}' for key in streams}
        if candidates is None:
            contacts = self._collect_all(frames, timestamps, detections, streams, labels, end)
        elif not candidates:
            contacts = {}
        else:
            try:
                contacts = self._collect_prioritized(frames, timestamps, detections, streams, candidates, labels, end,
                                                     counters)
            except SceneStorageError as error:
                LOG.warning('快速筛选回退到原取证流程：%s', error)
                counters['fallback_windows'] += 1
                counters['rechecked'] += len(candidates)
                # The shortlist's temporal constraints still apply on fallback.
                remaining = {key: streams[key] for key in candidates}
                contacts = self._collect_all(frames, timestamps, detections, remaining, labels, end)
        if self.candidate_filter:
            LOG.info('快速筛选，提前排除 %d 条，确认后跳过 %d 条，追加复核 %d 条',
                     counters['excluded'], counters['skipped'], counters['rechecked'])
            if self.profile is not None:
                self.stats.calls.update({f'filter_{key}': value for key, value in counters.items()})

        for key, (rows, coarse) in sorted(contacts.items(),
                                         key=lambda pair: (pair[1][1]['event']['frame_id'], pair[0])):
            LOG.info('%s，复核落点和靶盘', labels[key])
            sequence = streams[key]
            def mask_at(index):
                item = sequence[index]
                return unpack_instance(item).mask if item is not None else None

            def frame_at(index):
                image, = read_images([frames[index]])
                return image

            review = {'estimates': {'fusion': coarse}} if self.optimized else {}
            with self._stage('review'):
                results, rendered, review_times, _ = analyze_modes(
                    None, rows, self.config, ('fusion',), None, self.root, self.device,
                    frame_at=frame_at, mask_at=mask_at, parser=self.models.parser, **review)
            if self.profile is not None:
                if not self.optimized:
                    self.stats.calls['contact_estimate'] += 1
                self.stats.calls['schp_refinement'] += review_times['parser_inferences']
                self.stats.calls['ring_review'] += review_times['ring_calls']
                self.stats.seconds['shoe_refinement'] += review_times['refinement_seconds']
                self.stats.seconds['ring_review'] += review_times['ring_seconds']
            result = results['fusion']
            result['configuration'] = self.config.to_dict()
            approach_start = next(frame.time for frame, item in zip(frames, sequence) if item is not None)
            with self._stage('publish'):
                self.publish(Landing(frames, rendered, result, approach_start, key))
            self.reported.add(key)
        if self.profile is not None:
            self.profile.emit(dict(type='window', start=origin, end=frames[-1].time,
                                   frames=len(frames), candidates=len(streams),
                                   candidate_filter='landing' if self.candidate_filter else 'off'), self.cache)

    def _source(self, frames, timestamps, sequence=None):
        needed = (ref for index, ref in enumerate(frames) if sequence is None or sequence[index] is not None)
        with closing(self._images(needed, 'decode_evidence')) as images:
            for index, ref in enumerate(frames):
                image = next(images) if sequence is None or sequence[index] is not None else None
                yield image, timestamps[index], ref.timestamp_source

    def _observe(self, frames, source, detections, streams, **kwargs):
        times = dict(scene=0., ring_preview=0., parts=0., observation_recovery=0., depth=0.)
        if self.optimized or self.profile is not None:
            kwargs['inference_for'] = lambda index, image: FrameInference(
                frames[index], image, self.stats, self.cache, self.batch_size, self.verify_batch)
        with closing(source):
            observations = observe_frames(source, detections, streams, frames[0].size, self.models, times,
                                          ['stream']*len(frames), **kwargs)
        if self.profile is not None:
            for key in ('scene', 'ring_preview', 'parts', 'observation_recovery'):
                self.stats.seconds[key] += times[key]
        return observations

    def _collect_all(self, frames, timestamps, detections, streams, labels, end):
        window_label = '窗口总进度'
        totals = {window_label: len(frames)}
        totals.update({labels[key]: sum(item is not None for item in sequence)
                       for key, sequence in streams.items()})
        with frame_progress('逐帧分析进度', totals) as bars:
            scene, tracks, _, depths, exclusions, grounds, _ = self._observe(
                frames, self._source(frames, timestamps), detections, streams,
                candidate_frame_done=lambda key: bars[labels[key]].update(),
                frame_done=bars[window_label].update)
        LOG.info('逐帧分析结束，计算地面深度并判定首次触地')
        with self._stage('ground_depth'):
            add_depth_features(scene, np.asarray(depths, np.float32), np.asarray(exclusions), np.asarray(grounds))
        contacts = {}
        for key, rows in tracks.items():
            if result := self._confirm(key, rows, frames, end):
                contacts[key] = (rows, result)
        return contacts

    def _collect_prioritized(self, frames, timestamps, detections, streams, candidates, labels, end, counters):
        with SceneStore(self.scratch_dir, len(frames), frames[0].size) as scratch:
            window_label = '窗口帧'
            with frame_progress('场景与深度进度', {window_label: len(frames)}) as bars:
                scene, _, _, depths, exclusions, grounds, _ = self._observe(
                    frames, self._source(frames, timestamps), detections, {}, save_scene=scratch.save,
                    frame_done=bars[window_label].update)
            with self._stage('ground_depth'):
                prepared, _ = prepare_depth_features(
                    scene, np.asarray(depths, np.float32), np.asarray(exclusions), np.asarray(grounds))
            del depths, exclusions, grounds
            with self._stage('candidate_rank'):
                ranked = rank_candidates(candidates, streams, scene, timestamps)

            def review(key):
                sequence = streams[key]
                def scene_at(index):
                    terrain, depth = scratch.read(index) if sequence[index] is not None else (None, None)
                    return scene[index], terrain, depth

                label = labels[key]
                with frame_progress('逐轨复核进度', {label: sum(item is not None for item in sequence)}) as bars:
                    _, tracks, _, _, _, _, _ = self._observe(
                        frames, self._source(frames, timestamps, sequence), detections, {key: sequence},
                        scene_at=scene_at, candidate_frame_done=lambda _: bars[label].update())
                rows = tracks[key]
                with self._stage('ground_depth'):
                    for row, ground in zip(rows, prepared, strict=True):
                        if row['feet']:
                            apply_frame_depth(row, ground)
                result = self._confirm(key, rows, frames, end)
                return (rows, result) if result is not None else None

            return review_in_order(ranked, review, counters)

    def _confirm(self, key, rows, frames, end):
        with self._stage('contact_estimate'):
            result = estimate(rows, 'fusion', self.config)
        if self.profile is not None:
            self.stats.calls['contact_estimate'] += 1
        if result['status'] != 'confirmed_estimate':
            return None
        contact = frames[result['event']['frame_id']].time
        if not self.consumed_until - 1e-7 <= contact < end:
            return None
        label = f'person_{key}'
        selection = {'estimates': {label: result}} if self.optimized else {}
        with self._stage('athlete_role'):
            chosen, _, _ = choose_landing_athlete({label: rows}, self.config, **selection)
        if self.profile is not None and not self.optimized:
            self.stats.calls['contact_estimate'] += 1
        return result if chosen is not None else None

    def _prune(self, latest):
        keep = self.consumed_until - BEFORE
        for key, history in self.motion.items():
            if (key not in self.reported and history.last_descent is not None
                    and history.last_descent >= latest - BEFORE):
                keep = min(keep, history.first_time)
        first = next((i for i, item in enumerate(self.frames) if item.source.time >= keep), len(self.frames))
        self.frames = self.frames[first:]
        if self.cache is not None:
            self.cache.discard_before(self.frames[0].source.time if self.frames else float('inf'))
        retained = {item['candidate_id'] for frame in self.frames for item in frame.detections}
        retained.update(self.associator.active)
        self.motion = {key: value for key, value in self.motion.items() if key in retained}
        self.reported.intersection_update(retained)

    def _release_sources(self):
        oldest = self.frames[0].source.time if self.frames else float('inf')
        while self.sources and self.sources[0][1] < oldest:
            path, _ = self.sources.popleft()
            if self.delete_sources:
                path.unlink(missing_ok=True)

    def finish_shot(self):
        self._analyze(float('inf'))
        self.frames.clear()
        if self.cache is not None:
            self.cache.clear()

    def finish(self):
        self.finish_shot()
        self._release_sources()
