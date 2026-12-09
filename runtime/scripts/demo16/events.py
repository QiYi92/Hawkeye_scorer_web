"""Create landing clips from a rolling buffer while reviews run in order."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass
import logging
from math import floor
from threading import Event
from time import perf_counter

from demo17.landing import LandingEvent

from .analysis import AFTER
from .stream import VideoFrame, read_images

LOG = logging.getLogger('demo16')
POSE_STAGES = {'searching': 'pose_waiting', 'approach': 'pose_approach', 'pending': 'pose_contact'}
PRE_ROLL = 30.
CONTACT_TOLERANCE = .5
STATE_LABELS = {'searching': '等待运动员降落', 'approach': '跟踪进场运动员',
                'pending': '等待触地确认'}


@dataclass(frozen=True)
class LandingClip:
    event: LandingEvent
    frames: tuple[VideoFrame, ...]
    anchors: dict[VideoFrame, tuple[int, int, int, int]]


class PosePipeline:
    def __init__(self, pose, fps, review, publish, *, delete_sources, profile=None, cancelled=None, on_stage=None):
        self.pose = pose
        self.fps = fps
        self.review = review
        self.publish = publish
        self.delete_sources = delete_sources
        self.profile = profile
        self.frames = deque()
        self.samples = deque()
        self.pending = []
        self.jobs = deque()
        self.on_queue = None
        self.on_stage = on_stage
        self.sources = set()
        self.generation = 0
        self.sample_origin = None
        self.sample_slot = -1
        self.state = None
        self.cancelled = cancelled if cancelled is not None else Event()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='Demo16 review')

    def consume(self, segment):
        self._reap()
        if self.profile is not None:
            self.profile.start()
        total = len(segment)
        self._report_pose(0, total)
        with closing(read_images(segment)) as images:
            for index, (frame, image) in enumerate(zip(segment, images, strict=True), 1):
                self._observe(frame, image)
                self._report_pose(index, total)
        self.sources.update(frame.path for frame in segment)
        self.poll()

    def _report_pose(self, processed, total):
        if self.on_stage is not None:
            stage = 'pose_confirmed' if self.pending else POSE_STAGES.get(self.state, 'pose_waiting')
            self.on_stage(stage, processed, total)

    def poll(self):
        self._reap()
        self._release_sources()

    def _observe(self, frame, image):
        if frame.discontinuity:
            self._finish_shot()
            self.generation += 1
            self.sample_origin = frame.time
            self.sample_slot = -1
            self.state = None
        if self.sample_origin is None:
            raise RuntimeError('视频流缺少起始帧')
        self.frames.append(frame)
        cutoff = frame.time - PRE_ROLL
        while self.frames[0].time < cutoff - 1e-8:
            self.frames.popleft()
        while self.samples and self.samples[0][0].time < cutoff - 1e-8:
            self.samples.popleft()

        waiting = []
        for event, frames, anchors in self.pending:
            deadline = event.contact + AFTER + CONTACT_TOLERANCE
            if frame.time <= deadline + 1e-8:
                frames.append(frame)
            if frame.time >= deadline - 1e-8:
                self._submit(event, frames, anchors)
            else:
                waiting.append((event, frames, anchors))
        self.pending = waiting

        slot = floor((frame.time - self.sample_origin + .001) * self.fps)
        if slot <= self.sample_slot:
            return
        self.sample_slot = slot
        with self.profile.stage('pose') if self.profile is not None else nullcontext():
            view = self.pose.analyze(image, frame.time, self.generation)
        epoch = self.pose.track_epoch
        self.samples.append((frame, epoch, {obs.track: obs.box for obs in self.pose.observations}))
        if view.event is not None:
            event = view.event
            frames = [ref for ref in self.frames if ref.time >= event.first_seen - 1e-8]
            anchors = {ref: boxes[event.track] for ref, source_epoch, boxes in self.samples
                       if source_epoch == epoch and ref.time >= event.first_seen - 1e-8 and event.track in boxes}
            local_delay = (f'，分段就绪后用时 {perf_counter()-frame.segment_ready:.2f} 秒'
                           if frame.segment_ready is not None else '')
            LOG.info('姿态确认降落，候选触地 %.3f 秒，确认延迟 %.2f 视频秒%s，正在保留落地后画面',
                     event.contact, event.confirmed - event.contact, local_delay,
                     extra={'terminal_message': True})
            self.pending.append((event, frames, anchors))
        if view.state != self.state and view.state in STATE_LABELS:
            LOG.info('%s', STATE_LABELS[view.state], extra={'terminal_message': True})
        self.state = view.state

    def _submit(self, event, frames, anchors):
        clip = LandingClip(event, tuple(frames), anchors)
        LOG.info('降落片段已封存 %.3f–%.3f 秒（%d 帧），提交单人复核',
                 clip.frames[0].time, clip.frames[-1].time, len(clip.frames),
                 extra={'terminal_message': True})
        if self.on_stage is not None:
            self.on_stage('clip_sealed')
        self.jobs.append((clip, self.worker.submit(self._review, clip)))
        if self.on_queue is not None:
            self.on_queue(len(self.jobs))

    def _review(self, clip):
        landing = self.review(clip, self.cancelled)
        if not self.cancelled.is_set():
            if self.on_stage is not None:
                self.on_stage('review_complete', 1, 1)
            self.publish(landing)

    def _reap(self, *, wait=False):
        while self.jobs and (wait or self.jobs[0][1].done()):
            self.jobs[0][1].result()
            self.jobs.popleft()
            if self.on_queue is not None:
                self.on_queue(len(self.jobs))

    def _release_sources(self):
        retained = {ref.path for ref in self.frames}
        retained.update(ref.path for _, frames, _ in self.pending for ref in frames)
        retained.update(ref.path for clip, _ in self.jobs for ref in clip.frames)
        expired = self.sources - retained
        if self.delete_sources:
            for path in expired:
                path.unlink(missing_ok=True)
        self.sources.difference_update(expired)

    def _finish_shot(self):
        for event, frames, anchors in self.pending:
            self._submit(event, frames, anchors)
        self.pending.clear()
        self.frames.clear()
        self.samples.clear()

    def end_shot(self):
        self._finish_shot()
        self.poll()

    def finish(self):
        self._finish_shot()
        self._reap(wait=True)
        self.worker.shutdown()
        self._release_sources()

    def abort(self):
        self.cancelled.set()
        self.worker.shutdown(wait=False, cancel_futures=True)
