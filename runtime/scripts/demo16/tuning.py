"""Offline review calibration. A cache miss always selects scalar inference."""
from copy import copy
from hashlib import sha256
import json
import logging
import os
import shutil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory, NamedTemporaryFile

from demo15.extraction import digest

LOG = logging.getLogger('demo16')
MODELS = ('yolo26n-seg.pt', 'models/yolo26n-depth.pt', 'models/exp-schp-201908261155-lip.pth')


def calibration_path(root, device, args):
    import torch
    import ultralytics
    import cv2
    gpu = torch.cuda.get_device_properties(device)
    key = ['ver1.0.11', gpu.name, gpu.total_memory, torch.__version__, torch.version.cuda,
           torch.backends.cudnn.version(), cv2.__version__, ultralytics.__version__, args.review_prefetch, args.scene_workers, args.depth_on_pose,
           args.device, args.drain_on_pose_device, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           [640, 960, 768, 473], [digest(root / path) for path in MODELS]]
    name = sha256(json.dumps(key).encode()).hexdigest()
    return Path.home() / '.cache' / 'hawkeye' / (name + '.json')


def resolve(root, device, args):
    default = 2 if args.review_mode == 'optimized' else 1
    sizes = [default if n == 'auto' else int(n) for n in args.batch_options]
    resolution = None
    if args.review_mode == 'reference':
        sizes = [1, 1, 1]
    elif args.review_mode == 'auto' and device.startswith('cuda') and args.batch_options == ('auto',) * 3:
        try:
            path = calibration_path(root, device, args)
            data = json.loads(path.read_text())
            if (data['events'] >= 100 and data['speedup'] > 1 and data['batch'] in (2, 4, 8)
                    and len(data['size']) == 2):
                resolution = tuple(data['size'])
                sizes = [int(data['batch'])] * 3
        except (OSError, ValueError, TypeError, KeyError):
            LOG.info('未找到有效调优记录，使用单帧复核')
    seg, depth, schp = sizes
    LOG.info('复核 %s 分割/深度/人体批大小 %s', device, sizes, extra={'terminal_message': True})
    return dict(batches=(seg, depth, args.review_prefetch), schp_batch=schp, resolution=resolution)


def compare(reference, candidate):
    if not reference['events']:
        raise ValueError('基准回放没有降落事件，无法验证')
    if candidate['media_seconds'] != reference['media_seconds']:
        raise ValueError('回放长度不一致')
    if len(candidate['events']) != len(reference['events']):
        raise ValueError('降落事件数量不一致')
    for index, (a, b) in enumerate(zip(reference['events'], candidate['events']), 1):
        if a != b:
            fields = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            raise ValueError(f'第 {index} 个事件不一致：{fields}')
    if any(candidate['calls'].get(k) for k in ('batch_retries', 'review_schp_batch_fallback')):
        raise ValueError('批处理发生回退')


def verify(args, root, output, run, stop_requested):
    """Never expose a candidate workbook to the Web importer during verification."""
    tune = args.tune_review
    report = []
    baseline = None
    device = None
    winner = None
    repetitions = 3 if tune else 1
    for batch in ([1, 2, 4, 8] if tune else [1, None]):
        times = []
        for repetition in range(repetitions):
            if stop_requested():
                raise RuntimeError('回放验证已取消')
            trial = copy(args)
            trial.profile = True
            if batch == 1:
                trial.review_schp_batch = 1
            trial.verify_inference = trial.tune_review = False
            trial.review_mode = 'reference' if batch == 1 else 'optimized'
            if batch is not None:
                trial.batch_options = (str(batch),) * 3
            trial.verify_review_schp_batch = batch != 1 and args.verify_review_schp_batch
            with TemporaryDirectory(dir=output) as folder:
                trial.output = Path(folder)
                run(trial, stop_requested=stop_requested)
                record = json.loads((trial.output / 'timing.jsonl').read_text())
                record['trial'] = {'mode': trial.review_mode, 'options': trial.batch_options,
                                   'repetition': repetition + 1}
                report.append(record)
                (output / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
                if not tune and batch is None and not stop_requested():
                    compare(baseline, record)
                    for file in trial.output.glob('*.mp4'):
                        shutil.move(file, output / file.name)
                    for name in ('timing.jsonl', '成绩.xlsx'):
                        shutil.move(trial.output / name, output / name)
            if stop_requested():
                raise RuntimeError('回放验证中断')
            if baseline is None:
                baseline = record
                device = record['review_device']
                if tune and not device.startswith('cuda'):
                    raise ValueError('自动调优需要 CUDA 复核设备')
            try:
                compare(baseline, record)
                if tune and batch > 1 and any(item['headroom'] < .2 for item in record['reviews']):
                    raise ValueError('显存余量低于 20%')
            except ValueError as error:
                if not tune or batch == 1:
                    raise
                LOG.warning('批大小 %s 未通过验证：%s', batch, error)
                break
            times.append(record['wall_seconds'])
        if len(times) != repetitions:
            continue
        if batch == 1:
            base_seconds = median(times)
        else:
            speedup = base_seconds / median(times)
            LOG.info('批大小 %s，%d 个事件一致，加速 %.3fx', batch or trial.batch_options,
                     len(record['events']), speedup)
            if tune and speedup > 1 and (winner is None or speedup > winner['speedup']):
                winner = dict(batch=batch, speedup=speedup, events=len(record['events']))
    if not tune:
        return output
    sizes = {tuple(item['size']) for item in baseline['reviews']}
    if winner and winner['events'] >= 100 and len(sizes) == 1:
        winner['size'] = sizes.pop()
        path = calibration_path(root, device, args)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
            json.dump(winner, tmp)
        os.replace(tmp.name, path)
        LOG.info('已保存复核配置 %s', winner)
    else:
        LOG.warning('没有满足精度、速度、统一分辨率及 100 事件要求的配置')
    return output
