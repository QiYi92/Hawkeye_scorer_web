"""Run YOLO11 pose on Rockchip while sharing the existing pose postprocessing."""
from types import SimpleNamespace

import numpy as np

from .rknn import RKNNError, RKNNModel


class RKNNPose:
    def __init__(self, path, confidence):
        from ultralytics.data.augment import LetterBox
        from ultralytics.models.yolo.pose import PosePredictor

        self.runtime = RKNNModel(path)
        try:
            _, _, height, width = self.runtime.input_shape
            anchors = sum((height // stride) * (width // stride) for stride in (8, 16, 32))
            if height % 32 or width % 32 or self.runtime.output_shape != (1, 56, anchors):
                raise RKNNError('RKNN 模型输出须为 YOLO11 原始姿态预测，请使用项目导出脚本')
            self.resize = LetterBox(new_shape=(height, width))
            self.predictor = PosePredictor(overrides={'conf': confidence, 'device': 'cpu', 'verbose': False})
            self.predictor.model = SimpleNamespace(names={0: 'person'}, kpt_shape=(17, 3))
            self.predictor.batch = ([''], None, None)
        except BaseException:
            self.close()
            raise

    def predict(self, *, source, **_):
        import torch

        image = self.resize(image=source)
        tensor = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255
        output = self.runtime.infer(tensor)
        if not np.isfinite(output).all():
            raise RKNNError('RKNN 姿态模型返回非有限值')
        return self.predictor.postprocess(torch.from_numpy(output), torch.from_numpy(tensor), [source])

    def close(self):
        self.runtime.close()
