from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from run_demo16 import Capture, run_capture


class CapturePipelineTest(TestCase):
    def test_capture_runs_during_initialization_and_processing(self):
        first_received, first_processing, second_received = Event(), Event(), Event()
        processed, updates = [], []

        def receive(capture, destination):
            capture.on_segment_received()
            capture.queue.put(('first',))
            first_received.set()
            if not first_processing.wait(5):
                raise RuntimeError('Processing did not start while receiving')
            capture.on_segment_received()
            capture.queue.put(('second',))
            capture.clock.end = 2
            second_received.set()
            return 0

        def consume(segment):
            processed.append(segment)
            if segment == ('first',):
                first_processing.set()
                self.assertTrue(second_received.wait(5))

        analyzer = SimpleNamespace(consume=consume, finish=lambda: None, poll=lambda: None)

        def make_analyzer():
            self.assertTrue(first_received.wait(5))
            return analyzer

        args = SimpleNamespace(rtsp_url='fixture', stream_duration=2, pipeline='pose', keep_source=False)
        with TemporaryDirectory() as directory, patch.object(Capture, '_capture_connection', receive):
            clock, returned = run_capture(args, Path(directory), make_analyzer, SimpleNamespace(),
                                          on_segments=lambda **update: updates.append(update))
        self.assertEqual(updates, [{'received': 1}, {'started': 1}, {'received': 1},
                                   {'completed': 1}, {'started': 1}, {'completed': 1}])
        self.assertIs(returned, analyzer)
        self.assertEqual(clock.end, 2)
        self.assertEqual(processed, [('first',), ('second',)])

    def test_capture_pose_and_review_overlap(self):
        from demo16.events import PosePipeline
        from demo16.stream import VideoFrame
        from demo17.landing import LandingEvent

        reviewing, processing, received = Event(), Event(), Event()
        published = []

        def receive(capture, destination):
            capture.queue.put((first,))
            capture.queue.put((second,))
            if not (processing.wait(5) and reviewing.wait(5)):
                raise RuntimeError('Pose and review did not overlap')
            capture.queue.put((third,))
            capture.clock.end = 8
            received.set()
            return 0

        def review(clip, cancelled):
            reviewing.set()
            self.assertTrue(received.wait(5))
            return clip.event.track

        def analyze(image, timestamp, generation):
            if timestamp == 5:
                processing.set()
                self.assertTrue(received.wait(5))
            event = LandingEvent(1, 0., 0., 0., None) if timestamp == 0 else None
            return SimpleNamespace(event=event, state='searching')

        def images(segment, **options):
            yield None

        pose = SimpleNamespace(analyze=analyze, track_epoch=0, observations=[])
        args = SimpleNamespace(rtsp_url='fixture', stream_duration=8, pipeline='pose', keep_source=False)
        with TemporaryDirectory() as directory, patch.object(Capture, '_capture_connection', receive), \
                patch('demo16.events.read_images', images):
            first, second, third = [
                VideoFrame(Path(directory)/f'{t}.ts', 0, t, 30., (16, 16), t == 0, 'source_pts')
                for t in (0, 5, 7)
            ]
            pipeline = PosePipeline(pose, 15, review, published.append, delete_sources=False)
            try:
                run_capture(args, Path(directory), lambda: pipeline, SimpleNamespace())
                self.assertEqual(published, [1])
            finally:
                pipeline.abort()
