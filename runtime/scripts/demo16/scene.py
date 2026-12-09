"""Window-local, lossless scratch space for native scene depth and terrain."""
from pathlib import Path
import shutil
from tempfile import TemporaryFile, gettempdir

import numpy as np


SCENE_LIMIT_BYTES = 4 * 1024**3
FREE_SPACE_MARGIN = 256 * 1024**2


class SceneStorageError(RuntimeError):
    pass


class SceneStore:
    def __init__(self, directory, frame_count, size):
        w, h = size
        self.shape = (h, w)
        self.plane_bytes = w*h
        self.record_bytes = self.plane_bytes*5
        required = frame_count*self.record_bytes
        directory = directory or gettempdir()
        try:
            if required > SCENE_LIMIT_BYTES or shutil.disk_usage(Path(directory)).free < required + FREE_SPACE_MARGIN:
                raise SceneStorageError('当前窗口的临时深度存储空间不足')
            self.file = TemporaryFile(dir=directory)
        except OSError as error:
            raise SceneStorageError(f'无法创建临时深度存储：{error}') from error

    def __enter__(self):
        return self

    def __exit__(self, error_type, *_):
        try:
            self.file.close()
        except OSError as error:
            if error_type is None:
                raise SceneStorageError(f'无法释放临时深度存储：{error}') from error

    def save(self, index, terrain, depth):
        if depth is None:
            raise RuntimeError('快速筛选要求原始深度证据')
        try:
            self.file.seek(index*self.record_bytes)
            self.file.write(np.ascontiguousarray(terrain, dtype=np.bool_).tobytes())
            self.file.write(np.ascontiguousarray(depth, dtype=np.float32).tobytes())
        except OSError as error:
            raise SceneStorageError(f'临时深度写入失败：{error}') from error

    def read(self, index):
        try:
            self.file.seek(index*self.record_bytes)
            data = self.file.read(self.record_bytes)
        except OSError as error:
            raise SceneStorageError(f'临时深度读取失败：{error}') from error
        if len(data) != self.record_bytes:
            raise SceneStorageError('临时深度帧不完整')
        terrain = np.frombuffer(data, np.bool_, self.plane_bytes).reshape(self.shape)
        depth = np.frombuffer(data, np.float32, offset=self.plane_bytes).reshape(self.shape)
        return terrain, depth
