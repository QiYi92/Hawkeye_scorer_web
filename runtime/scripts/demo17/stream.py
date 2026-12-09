"""Latest-frame capture and inference workers; bounded memory during live use."""
from dataclasses import dataclass
from threading import Condition
from time import monotonic

import cv2
import numpy as np

from .landing import View


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    generation: int
    sequence: int
    timestamp: float
    received: float


@dataclass(frozen=True)
class Preview:
    frame: Frame
    view: View


class Feed:
    def __init__(self):
        self.frame = None
        self.status = 'connecting'
        self.changed = Condition()

    def publish(self, frame, status):
        with self.changed:
            self.frame, self.status = frame, status
            self.changed.notify_all()

    def snapshot(self):
        with self.changed:
            return self.frame, self.status

    def next(self, previous, stop, timeout=.1):
        with self.changed:
            self.changed.wait_for(lambda: stop.is_set() or
                                  (self.frame is not None and self.frame is not previous), timeout)
            return self.frame


class StreamClock:
    """Use source timestamps when advancing, otherwise use receipt intervals."""
    def __init__(self):
        self.pts = self.received = None
        self.time = 0.

    def advance(self, pts, received):
        if self.received is not None:
            delta = pts-self.pts
            if delta == 0 or not np.isfinite(delta) or pts <= 0 or self.pts < 0:
                delta = received-self.received
            # A backwards clock is a discontinuity.
            self.time += max(.001, delta) if delta >= 0 else 1.
        self.pts, self.received = pts, received
        return self.time


def capture(feed, stop, source, replay=False):
    generation = sequence = 0
    parameters = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3500]
    while not stop.is_set():
        stream = cv2.VideoCapture(source, cv2.CAP_FFMPEG, parameters)
        try:
            if stream.isOpened():
                generation += 1
                fps = stream.get(cv2.CAP_PROP_FPS)
                if not 1 <= fps <= 120:
                    fps = 30.
                clock = StreamClock()
                origin = monotonic()
                index = 0
                while not stop.is_set():
                    ok, image = stream.read()
                    if not ok or image is None:
                        break
                    pts = stream.get(cv2.CAP_PROP_POS_MSEC)/1000
                    if replay and stop.wait(max(0., origin+index/fps-monotonic())):
                        return
                    received = monotonic()
                    stamp = clock.advance(pts, received)
                    # Keep a file's timebase rather than decoder timing during replay.
                    if replay:
                        stamp = pts if pts > 0 else index/fps
                    frame = Frame(image, generation, sequence, stamp, received)
                    feed.publish(frame, 'live')
                    index += 1
                    sequence += 1
        finally:
            stream.release()
        if replay:
            feed.publish(feed.snapshot()[0], 'ended' if sequence else 'failed')
            return
        feed.publish(None, 'reconnecting')
        stop.wait(1.)


def analyze(feed, stop, analyzer, publish, fps):
    previous = analyzed = None
    min_span = .98/fps  # Allow source timestamp rounding at the sampling boundary.
    while not stop.is_set():
        frame = feed.next(previous, stop)
        if stop.is_set() or frame is None or frame is previous:
            continue
        previous = frame
        if (analyzed is not None and frame.generation == analyzed.generation
                and 0 <= frame.timestamp-analyzed.timestamp < min_span):
            continue
        analyzed = frame
        view = analyzer.analyze(frame.image, frame.timestamp, frame.generation)
        current, _ = feed.snapshot()
        if current is not None and current.generation == frame.generation:
            publish(Preview(frame, view))


def select_preview(raw, result, now, max_age=.30):
    if (raw is not None and result is not None and result.frame.generation == raw.generation
            and now-result.frame.received <= max_age):
        return result
    return None
