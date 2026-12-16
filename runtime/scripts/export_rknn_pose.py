"""Export Hawkeye's YOLO11 pose graph and compile it with the board-matched RKNN Toolkit2."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def export_onnx(weights, output, size):
    from ultralytics import YOLO

    with TemporaryDirectory() as directory:
        local = Path(directory) / weights.name
        shutil.copyfile(weights, local)
        model = YOLO(str(local), task='pose')
        result = model.export(format='onnx', imgsz=tuple(size), batch=1, device='cpu',
                              dynamic=False, simplify=False, opset=12, nms=False)
        shutil.copyfile(result, output)


def compile_rknn(graph, output, target):
    from rknn.api import RKNN

    compiler = RKNN()
    try:
        with TemporaryDirectory(dir=output.parent) as directory:
            compiled = Path(directory) / output.name
            if compiler.config(target_platform=target, optimization_level=1) != 0:
                raise RuntimeError('RKNN 目标平台配置失败')
            if compiler.load_onnx(model=str(graph)) != 0:
                raise RuntimeError('RKNN 无法加载 ONNX 模型')
            if compiler.build(do_quantization=False) != 0:
                raise RuntimeError('RKNN 构建失败，请检查 Toolkit2 版本及构建日志')
            if compiler.export_rknn(str(compiled)) != 0:
                raise RuntimeError('RKNN 模型导出失败')
            compiled.replace(output)
    finally:
        compiler.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('onnx')
    export.add_argument('weights', type=Path)
    export.add_argument('output', type=Path)
    export.add_argument('--size', type=int, nargs=2, metavar=('HEIGHT', 'WIDTH'), default=(384, 640))
    build = commands.add_parser('rknn')
    build.add_argument('onnx', type=Path)
    build.add_argument('output', type=Path)
    build.add_argument('--target', default='rk3588')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == 'onnx':
        if any(dimension < 32 or dimension % 32 for dimension in args.size):
            parser.error('--size 两个维度都须为 32 的正整数倍')
        export_onnx(args.weights, args.output, args.size)
    else:
        compile_rknn(args.onnx, args.output, args.target)


if __name__ == '__main__':
    main()
