from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import run_demo16
from src.landing_detection.pose import PoseDetector, PoseDetectorConfig


class StubRuntime:
    input_shape = (1, 3, 384, 640)
    output_shape = (1, 56, 5040)

    def __init__(self, path):
        self.closed = False

    def infer(self, image):
        self.image = image
        y = np.zeros(self.output_shape, np.float32)
        y[0, :5, 0] = [320, 192, 100, 200, .9]
        y[0, 5:, 0] = np.tile([320, 192, .9], 17)
        return y

    def close(self):
        self.closed = True


class RKNNPoseTest(TestCase):
    @patch('src.landing_detection.rknn_pose.RKNNModel', StubRuntime)
    def test_uses_rgb_and_existing_pose_coordinates(self):
        with TemporaryDirectory() as directory, patch.dict('os.environ', {'YOLO_CONFIG_DIR': directory}):
            detector = PoseDetector(PoseDetectorConfig(model_name='pose.rknn', device='rknn'))
            frame = np.full((720, 1280, 3), (0, 128, 255), np.uint8)
            pose, = detector.detect_all(frame)
        runtime = detector.model.runtime
        np.testing.assert_allclose(runtime.image[0, :, 192, 320], [1, 128 / 255, 0])
        self.assertEqual(pose.bbox, (540, 160, 740, 560))
        self.assertEqual(pose.foot_points.left, (640, 360))
        detector.close()
        self.assertTrue(runtime.closed)

    def test_demo16_routes_pose_to_rknn_and_review_to_cpu(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / 'pose.rknn'
            args = run_demo16.parse_args([
                '--device', 'rknn', '--rknn-pose-model', str(model), '--output', str(Path(directory) / 'run'),
            ])
            with (patch.object(run_demo16, 'load_pose_analyzer') as load_pose,
                  patch.object(run_demo16, 'ReviewProcess') as review,
                  patch.object(run_demo16, 'PosePipeline'),
                  patch.object(run_demo16, 'run_capture', return_value=SimpleNamespace(end=0)),
                  patch.object(run_demo16.shutil, 'which', return_value='/usr/bin/ffmpeg')):
                run_demo16.run(args)
            self.assertEqual(load_pose.call_args.args[1], 'rknn')
            self.assertEqual(load_pose.call_args.kwargs['rknn_model'], model)
            self.assertEqual(review.call_args.args[1], 'cpu')
            load_pose.return_value.detector.close.assert_called_once()
