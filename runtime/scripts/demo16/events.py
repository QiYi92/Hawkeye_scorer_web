"""Create landing clips from a rolling buffer while reviews run in order."""
from collections import deque
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass
import logging
from math import floor
from threading import Condition, Event, Thread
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


@dataclass
class ReviewJob:
    clip: LandingClip
    queued_at: float
    result: Future | None = None


class ReviewMemoryError(RuntimeError):
    pass


class PosePipeline:
    def __init__(self, pose, fps, review, publish, *, delete_sources, profile=None, cancelled=None,
                 on_stage=None, serial_publish=False, drain_review=None, release_pose=None, can_assist=None, max_jobs=6):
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
        self.waiting = deque()
        self.active = {}
        self.on_queue = None
        self.on_stage = on_stage
        self.sources = set()
        self.generation = 0
        self.sample_origin = None
        self.sample_slot = -1
        self.state = None
        self.cancelled = cancelled if cancelled is not None else Event()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='Demo16 review')
        self.drain_worker = None
        self.drain_disabled = False
        self.drain_review = drain_review
        self.release_pose = release_pose
        self.serial_publish = serial_publish
        self.publisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix='Demo16 export')
        self.publication = None
        self.can_assist = can_assist
        self.max_jobs = max(1, max_jobs)
        self.condition = Condition()
        self.failure = None
        self.closing = False
        self.scheduler = Thread(target=self._schedule, name='Demo16 dispatch', daemon=True)
        self.scheduler.start()

    def consume(self, segment):
        self._check_failure()
        if self.profile is not None:
            self.profile.start()
            if segment[0].segment_ready is not None:
                self.profile.add_times({'segment_wait': perf_counter() - segment[0].segment_ready})
        total = len(segment)
        self._report_pose(0, total)
        with closing(read_images(segment, profile=self.profile, stage='pose_decode')) as images:
            for index, (frame, image) in enumerate(zip(segment, images, strict=True), 1):
                self._observe(frame, image)
                self._report_pose(index, total)
                self._check_failure()
        self.sources.update(frame.path for frame in segment)
        self.poll()

    def _report_pose(self, processed, total):
        if self.on_stage is not None:
            stage = 'pose_confirmed' if self.pending else POSE_STAGES.get(self.state, 'pose_waiting')
            self.on_stage(stage, processed, total)

    def poll(self):
        self._check_failure()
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
        job = ReviewJob(clip, perf_counter())
        with self.condition:
            self.condition.wait_for(lambda: len(self.jobs) < self.max_jobs or self.failure or self.closing)
            self._check_failure()
            if self.closing:
                raise CancelledError()
            if self.profile is not None:
                self.profile.add_times({'review_backpressure': perf_counter() - job.queued_at})
                job.queued_at = perf_counter()
            self.jobs.append(job)
            self.waiting.append(job)
            if self.on_queue is not None:
                self.on_queue(len(self.jobs))
            self.condition.notify_all()

    def _review(self, review, job):
        if self.cancelled.is_set():
            raise CancelledError()
        if self.profile is not None:
            self.profile.add_times({'review_queue': perf_counter() - job.queued_at})
        with self.profile.stage('review_wall') if self.profile is not None else nullcontext():
            landing = review(job.clip, self.cancelled)
        if self.on_stage is not None and not self.cancelled.is_set():
            self.on_stage('review_complete', 1, 1)
        return landing, perf_counter()

    def _publish(self, landing):
        if not self.cancelled.is_set():
            with self.profile.stage('publish_wall') if self.profile is not None else nullcontext():
                self.publish(landing)

    def _check_failure(self):
        if self.failure is not None:
            raise self.failure

    def _wake(self, future):
        with self.condition:
            self.condition.notify_all()

    def _schedule(self):
        # Only this thread assigns work and commits results in capture order.
        with self.condition:
            try:
                while not self.cancelled.is_set():
                    self._advance()
                    if self.closing and not self.jobs:
                        return
                    if not (any(job.result.done() for job in self.active.values()) or
                            (self.publication is not None and self.publication.done())):
                        self.condition.wait()
            except BaseException as error:
                self.failure = error
                self.condition.notify_all()

    def _advance(self):
        if self.publication is not None and self.publication.done():
            self.publication.result()
            self.publication = None
            self.jobs.popleft()
            if self.on_queue is not None:
                self.on_queue(len(self.jobs))
            self.condition.notify_all()

        for worker, job in list(self.active.items()):
            if not job.result.done():
                continue
            del self.active[worker]
            try:
                job.result.result()
            except ReviewMemoryError:
                if worker is self.worker:
                    raise
                self.drain_disabled = True
                LOG.warning('辅助复核显存不足，转回主复核设备', extra={'terminal_message': True})
                job.result = None
                self.waiting.appendleft(job)

        if self.jobs and self.publication is None:
            head = self.jobs[0]
            if head.result is not None and all(head is not job for job in self.active.values()):
                landing, reviewed_at = head.result.result()
                if self.profile is not None:
                    self.profile.add_times({'export_backpressure': perf_counter() - reviewed_at})
                self.publication = self.publisher.submit(self._publish, landing)
                self.publication.add_done_callback(self._wake)

        if self.waiting and not (self.serial_publish and self.publication is not None):
            self._assign(self.worker, self.review)
            if (self.waiting and not self.drain_disabled and self.drain_review is not None
                    and self.drain_worker not in self.active):
                if self.closing or (self.can_assist and self.can_assist()):
                    if self.drain_worker is None:
                        self.drain_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='Demo16 assist')
                    self._assign(self.drain_worker, self.drain_review)
        if self.on_stage is not None:
            self.on_stage('review_queue', len(self.waiting), len(self.active))

    def _assign(self, worker, reviewer):
        if worker not in self.active:
            job = self.waiting.popleft()
            self.active[worker] = job
            job.result = worker.submit(self._review, reviewer, job)
            job.result.add_done_callback(self._wake)

    def _release_sources(self):
        retained = {ref.path for ref in self.frames}
        retained.update(ref.path for _, frames, _ in self.pending for ref in frames)
        with self.condition:
            retained.update(ref.path for job in self.jobs for ref in job.clip.frames)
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
        with self.condition:
            if self.drain_review is not None and self.waiting:
                self.pose = None
                if self.release_pose is not None:
                    self.release_pose()
            self.closing = True
            self.condition.notify_all()
        self.scheduler.join()
        self._check_failure()
        self._shutdown()
        self._release_sources()

    def abort(self):
        self.cancelled.set()
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        self.scheduler.join()
        self._shutdown()

    def _shutdown(self):
        self.worker.shutdown(cancel_futures=True)
        if self.drain_worker is not None:
            self.drain_worker.shutdown(cancel_futures=True)
        self.publisher.shutdown(cancel_futures=True)
