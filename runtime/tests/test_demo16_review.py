from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from demo16.events import PosePipeline, ReviewMemoryError
from demo16.review import ClipReviewer
from demo16.stream import VideoFrame
from demo17.landing import LandingEvent


class DrainReviewTest(unittest.TestCase):
    def test_parallel_drain_keeps_publication_order(self):
        self.check_drain(False)

    def test_drain_gpu_out_of_memory_retries_on_primary(self):
        self.check_drain(True)

    def check_drain(self, out_of_memory):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'source.ts'
            path.touch()
            frame = VideoFrame(path, 0, 0., 30., (16, 16), True, 'source_pts')
            primary_calls, helper_calls, published = [], [], []
            pose_released = Event()
            helper_started = Event()

            def review(clip, cancelled):
                primary_calls.append(clip.event.track)
                if clip.event.track == 1:
                    self.assertTrue(helper_started.wait(5), 'the helper did not run alongside the primary review')
                return clip

            def drain_review(clip, cancelled):
                self.assertTrue(pose_released.is_set())
                helper_calls.append(clip.event.track)
                helper_started.set()
                if out_of_memory:
                    raise ReviewMemoryError('out of memory')
                return clip

            def publish(clip):
                self.assertTrue(path.exists())
                published.append(clip.event.track)

            pipeline = PosePipeline(object(), 15, review, publish, delete_sources=True,
                                    drain_review=drain_review, release_pose=pose_released.set)
            pipeline.sources.add(path)
            try:
                for track in (1, 2, 3):
                    pipeline._submit(LandingEvent(track, 0., 0., 0., None), [frame], {})
                self.assertFalse(helper_started.is_set())
                pipeline.finish()
                self.assertEqual(published, [1, 2, 3])
                self.assertEqual(helper_calls[0], 2)
                self.assertEqual(2 in primary_calls, out_of_memory)
                if out_of_memory:
                    self.assertEqual(helper_calls, [2])
                self.assertFalse(path.exists())
            finally:
                pipeline.abort()


class BatchReviewTest(unittest.TestCase):
    def test_coarse_labels_keep_frame_indices_across_gaps(self):
        class Parser:
            def parse(self, crop):
                return crop[..., 0].copy()

            def parse_batch(self, crops):
                return [self.parse(crop) for crop in crops]

        reviewer = ClipReviewer(Path('.'), 'cpu', None, schp_batch=4, verify_batch=True)
        reviewer.models = SimpleNamespace(parser=Parser())
        images = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(5)]
        item = dict(track_id=1, confidence=1., bbox=[0, 0, 8, 8], shape=(8, 8),
                    mask=np.packbits(np.ones((8, 8), dtype=bool)))
        sequence = [item, None, item, item, item]
        source = iter((image, i, 'source_pts') for i, image in enumerate(images))
        available = {}
        for index, (image, timestamp, _) in enumerate(reviewer._prefetch_parts(
            source, sequence, 7, available, Event()
        )):
            self.assertEqual(timestamp, index)
            if index in (0, 2, 3):
                np.testing.assert_array_equal(available.pop((index, 7)), image[..., 0])
            else:
                self.assertNotIn((index, 7), available)
        self.assertEqual(available, {})

    def test_batch_gpu_out_of_memory_preserves_remaining_frames(self):
        class OutOfMemoryError(RuntimeError):
            pass

        class Parser:
            torch = SimpleNamespace(OutOfMemoryError=OutOfMemoryError)

            def parse_batch(self, crops):
                raise OutOfMemoryError()

        reviewer = ClipReviewer(Path('.'), 'cpu', None, schp_batch=2)
        reviewer.models = SimpleNamespace(parser=Parser())
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        item = dict(track_id=1, confidence=1., bbox=[0, 0, 8, 8], shape=(8, 8),
                    mask=np.packbits(np.ones((8, 8), dtype=bool)))
        available = {}
        source = ((image, i, 'source_pts') for i in range(5))
        frames = list(reviewer._prefetch_parts(source, [item] * 5, 7, available, Event()))
        self.assertEqual([frame[1] for frame in frames], list(range(5)))
        self.assertEqual(available, {})


class LiveReviewTest(unittest.TestCase):
    def make_pipeline(self, review, publish, **options):
        pipeline = PosePipeline(object(), 15, review, publish, delete_sources=False, **options)
        self.addCleanup(pipeline.abort)
        return pipeline

    def submit(self, pipeline, track):
        frame = VideoFrame(Path('test.ts'), 0, 0., 30., (16, 16), True, 'source_pts')
        pipeline._submit(LandingEvent(track, 0., 0., 0., None), [frame], {})

    def test_continues_without_polling_while_pose_is_busy(self):
        release, published = Event(), Event()
        def review(clip, cancelled):
            self.assertTrue(release.wait(3))
            return clip.event.track

        output = []
        def publish(track):
            output.append(track)
            if track == 2:
                published.set()

        pipeline = self.make_pipeline(review, publish)
        self.submit(pipeline, 1)
        self.submit(pipeline, 2)
        release.set()
        self.assertTrue(published.wait(5))
        self.assertEqual(output, [1, 2])
        pipeline.finish()

    def test_helper_reuses_slot_before_first_result(self):
        third, release = Event(), Event()
        output = []
        def primary(clip, cancelled):
            self.assertTrue(release.wait(5))
            return clip.event.track

        def helper(clip, cancelled):
            if clip.event.track == 3:
                third.set()
            return clip.event.track

        pipeline = self.make_pipeline(primary, output.append, drain_review=helper, can_assist=lambda: True)
        for track in (1, 2, 3):
            self.submit(pipeline, track)
        try:
            self.assertTrue(third.wait(3))
            self.assertEqual(output, [])
        finally:
            release.set()
        pipeline.finish()
        self.assertEqual(output, [1, 2, 3])

    def test_bounded_queue_serial_export(self):
        counts, output = [], []
        def review(clip, cancelled):
            self.assertEqual(len(output), clip.event.track - 1)
            return clip.event.track

        pipeline = self.make_pipeline(review, output.append, serial_publish=True, max_jobs=2)
        pipeline.on_queue = counts.append
        for track in range(1, 21):
            self.submit(pipeline, track)
        pipeline.finish()
        self.assertLessEqual(max(counts), 2)
        self.assertEqual(counts[-1], 0)
        self.assertEqual(output, list(range(1, 21)))

    def test_failure_wakes_producer(self):
        def review(clip, cancelled):
            raise ValueError('review failed')

        pipeline = self.make_pipeline(review, self.fail, max_jobs=1)
        self.submit(pipeline, 1)
        with self.assertRaisesRegex(ValueError, 'review failed'):
            self.submit(pipeline, 2)

    def test_queue_snapshot_preserves_pose_and_review(self):
        from web.processing_progress import ProcessingProgress, read_processing_progress

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'progress.json'
            progress = ProcessingProgress(path, 'example')
            progress.report('pose_approach', 3, 5)
            progress.report('review_tracking', 10, 15)
            progress.report('review_queue', 4, 2)
            snapshot = read_processing_progress(path)
            self.assertEqual(snapshot['pose_processed'], 3)
            self.assertEqual(snapshot['stage'], 'review_tracking')
            self.assertEqual(snapshot['waiting_reviews'], 4)
            self.assertEqual(snapshot['active_reviews'], 2)
