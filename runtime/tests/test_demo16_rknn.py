import ctypes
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
from src.landing_detection.rknn import RKNNModel, _Input, _NCHW, _NHWC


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
    def test_infer_passes_the_model_input_layout_to_runtime(self):
        image = np.arange(24, dtype=np.float32).reshape(1, 3, 2, 4)
        for layout, expected in ((_NCHW, image), (_NHWC, image.transpose(0, 2, 3, 1))):
            with self.subTest(layout=layout):
                model = RKNNModel.__new__(RKNNModel)
                model._ctx = ctypes.c_uint64(1)
                model._input_format = layout
                model.input_shape = image.shape
                model.output_shape = (1, 56, 1)

                def runtime_call(name, *args):
                    if name == 'inputs_set':
                        inputs = ctypes.cast(args[-1], ctypes.POINTER(_Input)).contents
                        self.assertEqual(inputs.format, layout)
                        values = (ctypes.c_float * image.size).from_address(inputs.buffer)
                        np.testing.assert_array_equal(np.ctypeslib.as_array(values), expected.ravel())

                with patch.object(model, '_call', side_effect=runtime_call) as call:
                    model.infer(image)
                self.assertEqual(call.call_args_list[0].args[0], 'inputs_set')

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
                  patch.object(run_demo16, 'run_capture',
                               side_effect=lambda args, output, make, *rest, **kwargs: (SimpleNamespace(end=0), make())),
                  patch.object(run_demo16.shutil, 'which', return_value='/usr/bin/ffmpeg')):
                run_demo16.run(args)
            self.assertEqual(load_pose.call_args.args[1], 'rknn')
            self.assertEqual(load_pose.call_args.kwargs['rknn_model'], model)
            self.assertEqual(review.call_args.args[1], 'cpu')
            load_pose.return_value.detector.close.assert_called_once()
