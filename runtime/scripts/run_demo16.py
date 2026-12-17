"""Read a live RTSP source and publish a score workbook and landing clips."""
import argparse
from contextlib import ExitStack, nullcontext
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from queue import Empty
import shutil
import signal
import sys
from time import perf_counter
from urllib.parse import urlsplit

import psutil
from tqdm.contrib.logging import logging_redirect_tqdm

from demo15.core import ContactConfig
from demo16.analysis import StreamAnalyzer
from demo16.events import PosePipeline
from demo16.output import Results
from demo16.profile import RunProfile
from demo16.progress import media_progress
from demo16.review import ReviewProcess
from demo16.stream import SHOT_END, Capture, MediaClock, probe_segment
from demo17.vision import load_pose_analyzer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_URL = 'rtsp://117.141.22.232:8554/live/spl-h265'
DEFAULT_DURATION = 300
LOG = logging.getLogger('demo16')


def duration(value):
    if value.lower() == 'false':
        return None
    try:
        seconds = int(value)
        if seconds > 0:
            return seconds
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('读取范围须为正整数秒或 false')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Demo16：读取 RTSP 视频，识别滑翔伞降落并计分')
    parser.add_argument('--rtsp-url', default=DEFAULT_URL)
    parser.add_argument('--stream-duration', type=duration, default=DEFAULT_DURATION,
                        help='从首个有效帧起接收的视频秒数，默认 300，false 为常驻运行')
    parser.add_argument('--device', default='mps', help='姿态推理设备，例如 cpu、cuda:0、mps 或 rknn')
    parser.add_argument('--rknn-pose-model', type=Path, help='与板卡 RKNN Runtime 兼容的 YOLO11 姿态模型')
    parser.add_argument('--review-device', help='复核设备，例如 cuda:0，same 表示使用姿态设备')
    parser.add_argument('--serial-publish', action='store_true', help='复核与视频导出串行，用于性能对照')
    env = os.environ.get
    parser.add_argument('--review-mode', choices=('auto', 'reference', 'optimized'),
                        default=env('HAWKEYE_REVIEW_MODE', 'auto'))
    parser.add_argument('--scene-workers', type=int, choices=range(9), default=env('HAWKEYE_SCENE_WORKERS'))
    parser.add_argument('--depth-on-pose', action=argparse.BooleanOptionalAction,
                        default={'1': True, '0': False}.get(env('HAWKEYE_DEPTH_ON_POSE')))
    parser.add_argument('--review-prefetch', type=int, choices=range(1, 5), default=env('HAWKEYE_REVIEW_PREFETCH', '2'))
    parser.add_argument('--review-cache-mib', default=env('HAWKEYE_REVIEW_CACHE_MIB', 'auto'))
    for name in ('seg', 'depth', 'review-schp'):
        parser.add_argument('--' + name + '-batch', choices=('auto', '1', '2', '4', '8'),
                            default=env('HAWKEYE_' + name.upper().replace('-', '_') + '_BATCH', 'auto'))
    parser.add_argument('--tune-review', action='store_true', help='离线 CUDA 批大小调优')
    parser.add_argument('--verify-inference', action='store_true', default=env('HAWKEYE_VERIFY_INFERENCE') == '1')
    parser.add_argument('--verify-review-schp-batch', action='store_true',
                        help='离线逐裁剪对照批量和单样本标签')
    parser.add_argument('--drain-on-pose-device', action='store_true',
                        help='双 CUDA 设备下，姿态卡有资源余量时并行复核积压事件')
    parser.add_argument('--output', type=Path, help='输出目录，须为新目录或空目录')
    parser.add_argument('--pipeline', choices=('pose', 'legacy'), help='默认 pose，legacy 用于原窗口流程对照')
    parser.add_argument('--analysis-fps', type=int, choices=range(6, 31), metavar='6–30',
                        help='实时姿态采样帧率，默认 15')
    parser.add_argument('--analysis-mode', choices=('reference', 'optimized'),
                        help='原流程分析模式，optimized 启用跨窗口推理缓存')
    parser.add_argument('--candidate-filter', choices=('off', 'landing'),
                        help='landing 优先复核单人降落并回查不确定轨迹')
    parser.add_argument('--profile', action='store_true', help='记录阶段计时、模型调用和逐事件签名')
    parser.add_argument('--replay-dir', type=Path, help='离线回放已封存的 TS 分段或拉流缓存目录')
    parser.add_argument('--keep-source', action='store_true', help='保留本次拉流分段，用于同源对照')
    parser.add_argument('--schp-batch', type=int, choices=(1, 2, 4),
                        help='实验性的 SCHP 批大小，默认 1')
    parser.add_argument('--verify-batch', action='store_true', help='逐裁剪比对批量与单样本标签，仅限离线回放')
    args = parser.parse_args(argv)
    if (args.verify_inference or args.tune_review) and not args.replay_dir:
        parser.error('推理验证仅支持离线回放')
    if args.scene_workers is not None and args.scene_workers not in range(9):
        parser.error('场景线程数需要在 0 至 8 之间')
    if args.review_prefetch not in range(1, 5):
        parser.error('预取批次数需要在 1 至 4 之间')
    if args.review_mode not in ('auto', 'reference', 'optimized'):
        parser.error('未知复核模式')
    args.batch_options = (args.seg_batch, args.depth_batch, args.review_schp_batch)
    if any(value not in ('auto', '1', '2', '4', '8') for value in args.batch_options):
        parser.error('批大小必须是 auto、1、2、4 或 8')
    args.review_schp_batch = int(args.review_schp_batch) if args.review_schp_batch != 'auto' else 1
    if args.review_cache_mib == 'auto':
        args.review_cache_mib = 256 if args.review_mode == 'reference' else min(
            4096 if psutil.virtual_memory().total >= 16 * 1024**3 else 512,
            psutil.virtual_memory().available // (8 * 1024**2))
    elif not args.review_cache_mib.isdecimal():
        parser.error('缓存必须是非负整数或 auto')
    args.review_cache_mib = int(args.review_cache_mib)
    legacy_options = any(option is not None for option in (args.analysis_mode, args.candidate_filter, args.schp_batch))
    legacy_options |= args.verify_batch
    args.pipeline = args.pipeline or ('legacy' if legacy_options else 'pose')
    if (args.device == 'rknn' or args.rknn_pose_model) and args.pipeline != 'pose':
        parser.error('RKNN 姿态模型仅用于 pose 流程')
    if (args.verify_inference or args.tune_review) and (args.pipeline != 'pose' or args.drain_on_pose_device):
        parser.error('复核校验需要 pose 流程和单路复核')
    if args.pipeline == 'legacy' and (args.review_schp_batch > 1 or args.verify_review_schp_batch):
        parser.error('复核 SCHP 批量参数仅用于 pose 流程')
    if args.verify_review_schp_batch and (args.review_mode == 'reference' or args.review_schp_batch == 1 or not args.replay_dir):
        parser.error('--verify-review-schp-batch 需要离线回放和批大小 2、4 或 8')
    if args.drain_on_pose_device and (args.pipeline != 'pose' or args.serial_publish):
        parser.error('--drain-on-pose-device 需要 pose 流程和异步导出')
    if args.pipeline == 'pose' and legacy_options:
        parser.error('旧分析参数需要 --pipeline legacy')
    if args.pipeline == 'legacy' and args.analysis_fps is not None:
        parser.error('--analysis-fps 仅用于 pose 流程')
    args.analysis_fps = args.analysis_fps or 15
    args.analysis_mode = args.analysis_mode or 'reference'
    args.candidate_filter = args.candidate_filter or 'off'
    args.schp_batch = args.schp_batch or 1
    if args.schp_batch > 1 and (args.analysis_mode != 'optimized' or not args.replay_dir):
        parser.error('--schp-batch > 1 仅用于 optimized 离线回放')
    if args.schp_batch > 1 and args.candidate_filter == 'landing':
        parser.error('单人优先复核期间，--schp-batch 需要使用 1')
    if args.verify_batch and args.schp_batch == 1:
        parser.error('--verify-batch 需要批大小 2、4 或 8')
    try:
        source = urlsplit(args.rtsp_url)
        if source.scheme != 'rtsp' or not source.hostname or not source.path:
            raise ValueError()
    except ValueError:
        parser.error('--rtsp-url 必须是带主机和路径的 RTSP 地址')
    return args


def run(args, *, stop_requested=lambda: False, on_progress=None, on_segments=None, on_stage=None):
    output = args.output or ROOT/'output'/f'demo16_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output = output.expanduser()
    if not output.is_absolute():
        output = ROOT/output
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'输出必须为新目录或空目录：{output}')
    output.mkdir(parents=True, exist_ok=True)
    if args.verify_inference or args.tune_review:
        from demo16.tuning import verify
        return verify(args, ROOT, output, run, stop_requested)
    started_at = perf_counter()
    device = args.device
    review_device = args.review_device
    if args.pipeline == 'pose' and device in ('auto', 'mps'):
        import torch

        if device == 'auto':
            device = ('cuda:0' if torch.cuda.is_available() else
                      'mps' if torch.backends.mps.is_available() else
                      'rknn' if args.rknn_pose_model else 'cpu')
            if review_device is None and device == 'cuda:0' and torch.cuda.device_count() > 1:
                ranked = sorted(range(torch.cuda.device_count()),
                                key=lambda index: torch.cuda.get_device_properties(index).total_memory,
                                reverse=True)
                review_device, device = (f'cuda:{index}' for index in ranked[:2])
        elif not torch.backends.mps.is_available():
            LOG.warning('当前环境无法使用 MPS，姿态识别和计分改用 CPU', extra={'terminal_message': True})
            device = 'cpu'
    rknn_options = {}
    if device == 'rknn':
        from src.landing_detection.rknn import RKNNError

        if args.rknn_pose_model is None:
            raise RKNNError('RKNN 姿态推理需要 HAWKEYE_RKNN_POSE_MODEL 或 --rknn-pose-model')
        if review_device in ('same', 'rknn'):
            raise RKNNError('精细复核需要 CPU 或 PyTorch 设备，请检查 HAWKEYE_REVIEW_DEVICE')
        review_device = review_device or 'cpu'
        rknn_options['rknn_model'] = args.rknn_pose_model
    if review_device in (None, 'same'):
        review_device = device
    if args.drain_on_pose_device:
        device, review_device = (f'cuda:{value}' if value.isdecimal() else value
                                 for value in (device, review_device))
        if not (device.startswith('cuda:') and review_device.startswith('cuda:') and device != review_device):
            raise ValueError('并行清队列需要分配两张不同的 CUDA 设备')
        import torch
        pose_index, review_index = (torch.device(value).index for value in (device, review_device))
        if pose_index == review_index or max(pose_index, review_index) >= torch.cuda.device_count():
            raise ValueError('并行清队列需要两张对 Worker 可见的 CUDA 设备')
    mode = 'pose' if args.pipeline == 'pose' else args.analysis_mode
    schp_batch = args.review_schp_batch if args.pipeline == 'pose' else args.schp_batch
    profile = RunProfile(output, mode, device, schp_batch) if args.profile else None
    results = Results(output, profile)
    for program in (('ffprobe',) if args.replay_dir else ('ffmpeg', 'ffprobe')):
        if shutil.which(program) is None:
            raise RuntimeError(f'PATH 中缺少 {program}')
    config = ContactConfig(**json.loads((ROOT/'configs/demo15_contact.json').read_text(encoding='utf-8')))
    delete_sources = not (args.replay_dir or args.keep_source)
    with ExitStack() as cleanup:
        def make_analyzer():
            if args.pipeline != 'pose':
                return StreamAnalyzer(ROOT, args.device, config, results.publish,
                                      optimized=args.analysis_mode == 'optimized', profile=profile,
                                      batch_size=args.schp_batch, verify_batch=args.verify_batch,
                                      candidate_filter=args.candidate_filter == 'landing', scratch_dir=output,
                                      delete_sources=delete_sources)
            LOG.info('姿态设备 %s，复核设备 %s', device, review_device,
                     extra={'terminal_message': True})
            from demo16.tuning import resolve
            primary = resolve(ROOT, review_device, args)
            parallel = args.review_mode == 'optimized' or primary['resolution'] is not None
            if args.review_mode != 'reference':
                primary['scene_workers'] = args.scene_workers if args.scene_workers is not None else (3 if parallel else 0)
                use_pose = parallel if args.depth_on_pose is None else args.depth_on_pose
                if (use_pose and not args.drain_on_pose_device and device.startswith('cuda:')
                        and review_device.startswith('cuda:') and device != review_device):
                    primary['depth_device'] = device
            LOG.info('场景线程 %d，深度设备 %s', primary.get('scene_workers', 0),
                     primary.get('depth_device', review_device), extra={'terminal_message': True})
            if profile is not None:
                profile.batch_size = primary['schp_batch']
            cache_bytes = args.review_cache_mib * 1024**2 // (2 if args.drain_on_pose_device else 1)
            reviewer = ReviewProcess(ROOT, review_device, config, profile, on_stage=on_stage,
                                     cache_bytes=cache_bytes,
                                     verify_batch=args.verify_review_schp_batch, **primary)
            cleanup.callback(reviewer.close)
            available = psutil.virtual_memory().available
            if available >= 3 * 1024**3 and (review_device == 'cpu' or review_device != device):
                reviewer.preload()
            else:
                LOG.info('可用内存较低或共享加速设备，复核模型按需加载')
            with profile.stage('pose_init') if profile is not None else nullcontext():
                pose = load_pose_analyzer(ROOT, device, args.analysis_fps, 'demo16', **rknn_options)
            if device == 'rknn':
                cleanup.callback(pose.detector.close)
            drain_reviewer = None
            if args.drain_on_pose_device:
                drain_reviewer = ReviewProcess(ROOT, device, config, profile, on_stage=on_stage,
                                               cache_bytes=cache_bytes,
                                               verify_batch=args.verify_review_schp_batch,
                                               cancelled=reviewer.cancelled, **resolve(ROOT, device, args))
                cleanup.callback(drain_reviewer.close)

            def can_assist():
                # Reserve headroom for pose inference and the two decode caches.
                try:
                    return (psutil.virtual_memory().available >= 4 * 1024**3 and
                            torch.cuda.mem_get_info(device)[0] >= 4 * 1024**3)
                except RuntimeError:
                    return False

            analyzer = PosePipeline(pose, args.analysis_fps, reviewer, results.publish,
                                    delete_sources=delete_sources, profile=profile, cancelled=reviewer.cancelled,
                                    on_stage=on_stage, serial_publish=args.serial_publish, drain_review=drain_reviewer,
                                    max_jobs=2 if available < 4 * 1024**3 else 6,
                                    can_assist=can_assist if drain_reviewer is not None else None,
                                    release_pose=torch.cuda.empty_cache if drain_reviewer is not None else None)
            cleanup.callback(analyzer.abort)
            return analyzer

        if profile is not None and args.pipeline == 'pose':
            profile.start()
        if args.replay_dir:
            analyzer = make_analyzer()
            clock = replay(args.replay_dir, args.stream_duration, analyzer, stop_requested, on_progress, on_segments)
        else:
            clock, analyzer = run_capture(args, output, make_analyzer, results, stop_requested,
                                          on_progress, on_segments, profile=profile)
    if profile is not None:
        profile.emit(dict(type='summary', media_seconds=clock.end, events=profile.events,
                          candidate_filter=args.candidate_filter, review_device=review_device,
                          serial_publish=args.serial_publish, review_cache_mib=args.review_cache_mib,
                          drain_on_pose_device=args.drain_on_pose_device,
                          wall_seconds=perf_counter()-started_at), getattr(analyzer, 'cache', None))
    LOG.info('完成：已接收 %.2f 秒，记录 %d 位运动员，成绩表 %s',
             clock.end, results.sheet.max_row - 1, output/'成绩.xlsx',
             extra={'terminal_message': f'分析完成：已接收 {clock.end:.2f} 秒，记录 {results.sheet.max_row - 1} 位运动员'})
    return output


def replay(directory, duration_seconds, analyzer, stop_requested=lambda: False, on_progress=None, on_segments=None):
    sources = sorted(directory.glob('*.ts')) or sorted(directory.glob('*/*.ts'))
    if not sources:
        raise ValueError(f'找不到 TS 分段：{directory}')
    clock = MediaClock()
    previous = None
    with media_progress('已读取视频', duration_seconds) as update:
        for path in sources:
            if stop_requested():
                break
            if path.parent != previous:
                clock.discontinuity()
            previous = path.parent
            profile = analyzer.profile
            with profile.stage('segment_probe') if profile is not None else nullcontext():
                probe = probe_segment(path)
            frames = tuple(clock.frames(path, probe, duration_seconds))
            update(clock.end)
            if frames and on_segments is not None:
                on_segments(received=1, started=1)
            if on_progress is not None:
                on_progress(clock.end, 0)
            if frames:
                analyzer.consume(frames)
                if on_segments is not None:
                    on_segments(completed=1)
            if duration_seconds is not None and clock.end >= duration_seconds - 1e-6:
                break
        analyzer.finish()
    return clock


def run_capture(args, output, make_analyzer, results, stop_requested=lambda: False,
                on_progress=None, on_segments=None, *, profile=None):
    spool = output/'.rtsp_spool'
    interrupted = False

    def stop_capture(signum, frame):
        nonlocal interrupted
        if interrupted:
            raise KeyboardInterrupt
        interrupted = True
        capture.stop()

    LOG.info('输出目录 %s，读取范围 %s', output,
             f'{args.stream_duration} 秒' if args.stream_duration is not None else '持续运行')
    pose_mode = args.pipeline == 'pose'
    with media_progress('已接收视频', args.stream_duration, show_counts=True) as update:
        def report_received(seconds, _queued):
            update(seconds, queued=capture.queue.qsize)
            if on_progress is not None:
                on_progress(seconds, _queued)

        def report_segment_received():
            if on_segments is not None:
                on_segments(received=1)

        capture = Capture(args.rtsp_url, spool, args.stream_duration, on_received=report_received,
                          on_segment_received=report_segment_received, notify_disconnect=pose_mode, profile=profile)
        analyzer = None
        started = False
        previous = signal.signal(signal.SIGINT, stop_capture)
        try:
            if stop_requested():
                capture.stop()
            capture.start()
            started = True
            results.on_recorded = lambda count: update(recorded=count)
            analyzer = make_analyzer()
            if pose_mode:
                analyzer.on_queue = lambda count: update(processing=count)
            stop_logged = False
            while True:
                if not interrupted and stop_requested():
                    stop_capture(None, None)
                if interrupted and not stop_logged:
                    LOG.info('停止接收，完成已接收画面的分析。再次 Ctrl+C 立即退出。',
                             extra={'terminal_message': '已停止接收，正在分析已接收画面'})
                    stop_logged = True
                try:
                    segment = capture.queue.get(timeout=.25)
                except Empty:
                    if pose_mode:
                        analyzer.poll()
                    continue
                if segment is None:
                    update(capture.clock.end, 0)
                    break
                update(queued=capture.queue.qsize)
                if segment is SHOT_END:
                    analyzer.end_shot()
                    continue
                if on_segments is not None:
                    on_segments(started=1)
                analyzer.consume(segment)
                if on_segments is not None:
                    on_segments(completed=1)
            analyzer.finish()
            if profile is not None:
                profile.add_times({'capture_drain': perf_counter() - capture.finished_at})
            if capture.error is not None:
                raise RuntimeError(f'拉流失败：{capture.error}') from capture.error
        except (Exception, KeyboardInterrupt):
            LOG.warning('已发布的结果位于 %s，未清理的原始分段位于 %s', output, spool,
                        extra={'terminal_message': '分析中断，已发布的结果与未清理分段仍可恢复'})
            raise
        finally:
            results.on_recorded = None
            if analyzer is not None and pose_mode:
                analyzer.on_queue = None
            capture.stop()
            if started:
                capture.wait()
            signal.signal(signal.SIGINT, previous)
    if not args.keep_source:
        shutil.rmtree(spool)
    return capture.clock, analyzer


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    try:
        with logging_redirect_tqdm():
            run(parse_args(argv))
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError) as error:
        print(f'Demo16 失败：{error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
