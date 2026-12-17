from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from demo15.extraction import DetectionModels
from demo16.review import ClipReviewer
from demo16.tuning import compare, resolve, verify
from run_demo16 import parse_args


class BatchedReviewTests(unittest.TestCase):
    def test_segmentation_order_and_missing_track(self):
        detector = DetectionModels.__new__(DetectionModels)
        detector.device = 'cpu'
        images = [np.zeros((3, 4, 3), np.uint8) for _ in range(2)]
        empty = SimpleNamespace(masks=None)
        detector.segmenter = SimpleNamespace(
            options={'persist': True},
            model=SimpleNamespace(track=lambda frames, **kwargs: [1, 2]),
            instances=lambda result: [])
        extra = SimpleNamespace(masks=SimpleNamespace(data=torch.ones((1, 3, 4))),
                                boxes=SimpleNamespace(xyxy=torch.tensor([[0., 0., 2., 2.]]),
                                                      conf=torch.tensor([.2])))
        detector.supplemental = SimpleNamespace(predict=lambda frames, **kwargs: [empty, extra])
        first, second = detector.detect_batch(images, 7)
        self.assertEqual(first, [])
        self.assertEqual(second[0].track_id, -801)

    def test_depth_prefetch_tail_and_order(self):
        reviewer = ClipReviewer(Path('.'), 'cpu', None, batches=(1, 2, 2))
        reviewer._depth = lambda group, cancelled: [item[0] * 10 for item in group]
        source = ((n, n, 'pts') for n in range(5))
        ready = {}
        with ThreadPoolExecutor(1) as pool:
            for i, item in enumerate(reviewer._prefetch_depth(source, pool, ready, Event())):
                self.assertEqual(ready.pop(i), item[0] * 10)
        self.assertEqual(i, 4)
        self.assertFalse(ready)

    def test_oom_restarts_clip_and_discards_tracking_state(self):
        reviewer = ClipReviewer(Path('.'), 'cpu', None, batches=(8, 4, 2), schp_batch=2)
        attempts = []
        def run(clip, cancelled):
            attempts.append((reviewer.seg_batch, reviewer.depth_batch, reviewer.schp_batch))
            self.assertIsNone(reviewer.detector)
            if reviewer.seg_batch > 1:
                reviewer.detector = object()
                raise torch.OutOfMemoryError()
            return 'complete'
        reviewer._run_clip = run
        self.assertEqual(reviewer(None, Event()), 'complete')
        self.assertEqual(attempts, [(8, 4, 2), (4, 2, 1), (2, 1, 1), (1, 1, 1)])

    def test_auto_and_reference(self):
        args = parse_args(['--review-mode', 'reference', '--seg-batch', '8'])
        self.assertEqual(resolve(None, 'cpu', args)['batches'][:2], (1, 1))
        args = parse_args(['--review-mode', 'auto'])
        with TemporaryDirectory() as folder, patch('demo16.tuning.calibration_path') as path:
            path.return_value = Path(folder)/'test.json'
            self.assertEqual(resolve(None, 'cuda:0', args)['schp_batch'], 1)
            path.return_value.write_text(json.dumps(dict(events=100, speedup=1.4, batch=4, size=[640, 480])))
            self.assertEqual(resolve(None, 'cuda:0', args)['schp_batch'], 4)
            self.assertEqual(resolve(None, 'cpu', args)['schp_batch'], 1)

    def test_event_mismatch_and_fallback_fail_verification(self):
        sample = dict(media_seconds=60, events=[{'score': 120}], calls={})
        compare(sample, sample)
        for change in (dict(events=[]), dict(events=[{'score': 119}]), dict(calls={'batch_retries': 1})):
            with self.assertRaises(ValueError):
                compare(sample, {**sample, **change})

    def test_calibration_uses_fastest_valid_median(self):
        args = parse_args(['--replay-dir', 'fixture', '--tune-review'])
        def run(trial, **kwargs):
            batch = int(trial.batch_options[0])
            sample = dict(media_seconds=300, events=[{'score': 120}] * 100, calls={},
                          reviews=[dict(size=[1280, 720], headroom=.1 if batch == 8 else .5)],
                          review_device='cuda:0', wall_seconds=100 / batch)
            (trial.output/'timing.jsonl').write_text(json.dumps(sample))
        with TemporaryDirectory() as folder, patch('demo16.tuning.calibration_path') as path:
            path.return_value = Path(folder)/'test.json'
            verify(args, None, Path(folder), run, lambda: False)
            self.assertEqual(json.loads(path.return_value.read_text())['batch'], 4)


class ParallelSceneTests(unittest.TestCase):
    def test_out_of_order_prepare_keeps_temporal_updates_ordered(self):
        from contextlib import ExitStack
        from demo16 import review
        second = Event()
        updates = []

        def prepare(frame, detections, size):
            if frame == 0:
                self.assertTrue(second.wait(3))
            if frame == 1:
                second.set()
            return frame, None, None, frame

        def update(index, frame, timestamp, data):
            updates.append(index)
            self.assertEqual(index, data[0])
            return index

        tracker = SimpleNamespace(target_size=(4, 4), update=update)
        reviewer = ClipReviewer(Path('.'), 'cpu', None, scene_workers=2)
        with ExitStack() as stack:
            stack.enter_context(patch.object(review, 'SceneTracker', return_value=tracker))
            stack.enter_context(patch.object(review, 'prepare_scene', prepare))
            stack.enter_context(patch.object(review, 'scene_masks', lambda frame, *args: frame))
            source = ((i, i / 30, 'pts') for i in range(9))
            stream, fetch = reviewer._scene_source(stack, source, [[]] * 9, (4, 4), Event())
            for index, item in enumerate(stream):
                self.assertEqual(item[0], index)
                self.assertEqual(fetch(index), (index, index))
        self.assertEqual(updates, list(range(9)))

    def test_secondary_oom_retries_on_primary_at_batch_one(self):
        reviewer = ClipReviewer(Path('.'), 'cuda:1', None, scene_workers=2, depth_device='cuda:0')
        attempts = []
        def run(clip, cancelled):
            attempts.append((reviewer.depth_device, reviewer.scene_workers))
            if len(attempts) == 1:
                raise torch.OutOfMemoryError('secondary')
            return 'ok'
        reviewer._run_clip = run
        with patch('torch.cuda.mem_get_info', return_value=(5 * 1024**3, 6 * 1024**3)), patch('torch.cuda.empty_cache'):
            self.assertEqual(reviewer(None, Event()), 'ok')
        self.assertEqual(attempts, [('cuda:0', 2), ('cuda:1', 0)])
