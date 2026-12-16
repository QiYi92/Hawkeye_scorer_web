"""Rockchip RKNN Runtime 1.6 C ABI for static, single-input pose models."""
import ctypes as c
from math import prod
from os import fsencode
from pathlib import Path

import numpy as np


class RKNNError(RuntimeError):
    """An RKNN model or runtime could not be used."""


# RK3588 Linux uses a 64-bit context. Tensor types and formats are C enums.
_context = c.c_uint64
_NCHW, _NHWC = 0, 1
_FLOAT32 = 0
_QUERY_IN_OUT_NUM, _QUERY_INPUT_ATTR, _QUERY_OUTPUT_ATTR = 0, 1, 2


class _IONumber(c.Structure):
    _fields_ = [('inputs', c.c_uint32), ('outputs', c.c_uint32)]


class _TensorAttr(c.Structure):
    _fields_ = [
        ('index', c.c_uint32), ('rank', c.c_uint32), ('dims', c.c_uint32 * 16),
        ('name', c.c_char * 256), ('elements', c.c_uint32), ('size', c.c_uint32),
        ('format', c.c_int), ('type', c.c_int), ('quantization', c.c_int),
        ('fractional_length', c.c_int8), ('zero_point', c.c_int32), ('scale', c.c_float),
        ('width_stride', c.c_uint32), ('size_with_stride', c.c_uint32),
        ('pass_through', c.c_uint8), ('height_stride', c.c_uint32),
    ]

    def shape(self):
        shape = tuple(self.dims[:self.rank])
        if not 0 < self.rank <= len(self.dims) or not all(shape) or prod(shape) != self.elements:
            raise RKNNError('RKNN 模型张量形状无效')
        return shape


class _Input(c.Structure):
    _fields_ = [('index', c.c_uint32), ('buffer', c.c_void_p), ('size', c.c_uint32),
                ('pass_through', c.c_uint8), ('type', c.c_int), ('format', c.c_int)]


class _Output(c.Structure):
    _fields_ = [('want_float', c.c_uint8), ('preallocated', c.c_uint8), ('index', c.c_uint32),
                ('buffer', c.c_void_p), ('size', c.c_uint32)]


class RKNNModel:
    def __init__(self, path, library='librknnrt.so'):
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise RKNNError('缺少 RKNN 姿态模型，请配置 HAWKEYE_RKNN_POSE_MODEL')
        try:
            self._runtime = c.CDLL(library)
            for name, types in (
                ('init', (c.POINTER(_context), c.c_char_p, c.c_uint32, c.c_uint32, c.c_void_p)),
                ('destroy', (_context,)),
                ('query', (_context, c.c_int, c.c_void_p, c.c_uint32)),
                ('inputs_set', (_context, c.c_uint32, c.POINTER(_Input))),
                ('run', (_context, c.c_void_p)),
                ('outputs_get', (_context, c.c_uint32, c.POINTER(_Output), c.c_void_p)),
                ('outputs_release', (_context, c.c_uint32, c.POINTER(_Output))),
            ):
                function = getattr(self._runtime, 'rknn_' + name)
                function.argtypes = types
                function.restype = c.c_int
        except (OSError, AttributeError) as exc:
            raise RKNNError('无法加载兼容的 librknnrt.so，请检查板卡上的 RKNN Runtime') from exc
        self._ctx = _context()
        self._call('init', c.byref(self._ctx), fsencode(path), 0, 0, None)
        try:
            counts = self._query(_QUERY_IN_OUT_NUM, _IONumber())
            if (counts.inputs, counts.outputs) != (1, 1):
                raise RKNNError('RKNN 姿态模型须有一个输入和一个原始输出')
            info = self._query(_QUERY_INPUT_ATTR, _TensorAttr())
            shape = info.shape()
            if len(shape) != 4 or shape[0] != 1 or info.format not in (_NCHW, _NHWC):
                raise RKNNError('RKNN 模型须使用静态单帧图像输入')
            n, channels, height, width = shape if info.format == _NCHW else (shape[0], shape[3], *shape[1:3])
            if channels != 3:
                raise RKNNError('RKNN 模型须使用三通道图像输入')
            self._input_format = info.format
            self.input_shape = n, channels, height, width
            self.output_shape = self._query(_QUERY_OUTPUT_ATTR, _TensorAttr()).shape()
        except BaseException:
            self.close()
            raise

    def _call(self, name, *args):
        code = getattr(self._runtime, 'rknn_' + name)(*args)
        if code:
            hint = '，请检查 NPU 设备权限、模型目标平台及 SDK 与驱动版本' if name == 'init' else ''
            raise RKNNError(f'RKNN {name} 失败（错误码 {code}）{hint}')

    def _query(self, command, info):
        self._call('query', self._ctx, command, c.byref(info), c.sizeof(info))
        return info

    def infer(self, image):
        if not self._ctx.value or image.shape != self.input_shape:
            raise RKNNError('RKNN 上下文已释放或输入尺寸不匹配')
        # Supply the model's input layout to avoid conversion in older RKNN runtimes.
        if self._input_format == _NHWC:
            image = image.transpose(0, 2, 3, 1)
        image = np.ascontiguousarray(image, dtype=np.float32)
        output = np.empty(self.output_shape, dtype=np.float32)
        input_buffer = _Input(0, image.ctypes.data, image.nbytes, 0, _FLOAT32, self._input_format)
        output_buffer = _Output(1, 1, 0, output.ctypes.data, output.nbytes)
        self._call('inputs_set', self._ctx, 1, c.byref(input_buffer))
        self._call('run', self._ctx, None)
        self._call('outputs_get', self._ctx, 1, c.byref(output_buffer), None)
        try:
            if output_buffer.buffer != output.ctypes.data or output_buffer.size != output.nbytes:
                raise RKNNError('RKNN 模型返回的输出缓冲区不符合预期')
        finally:
            self._call('outputs_release', self._ctx, 1, c.byref(output_buffer))
        return output

    def close(self):
        if self._ctx.value:
            self._runtime.rknn_destroy(self._ctx)
            self._ctx.value = 0
