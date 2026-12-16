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
        processed = []

        def receive(capture, destination):
            capture.queue.put(('first',))
            first_received.set()
            if not first_processing.wait(5):
                raise RuntimeError('Processing did not start while receiving')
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
            clock, returned = run_capture(args, Path(directory), make_analyzer, SimpleNamespace())
        self.assertIs(returned, analyzer)
        self.assertEqual(clock.end, 2)
        self.assertEqual(processed, [('first',), ('second',)])
