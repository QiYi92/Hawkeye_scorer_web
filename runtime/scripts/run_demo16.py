"""Read a live RTSP source and publish a score workbook and landing clips."""
import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
from queue import Empty
import shutil
import signal
import sys
from urllib.parse import urlsplit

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
    parser.add_argument('--device', default='mps')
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
    legacy_options = any(option is not None for option in (args.analysis_mode, args.candidate_filter, args.schp_batch))
    legacy_options |= args.verify_batch
    args.pipeline = args.pipeline or ('legacy' if legacy_options else 'pose')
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
        parser.error('--verify-batch 需要批大小 2 或 4')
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
    device = args.device
    if args.pipeline == 'pose' and device in ('auto', 'mps'):
        import torch

        if device == 'auto':
            device = ('cuda:0' if torch.cuda.is_available() else
                      'mps' if torch.backends.mps.is_available() else 'cpu')
        elif not torch.backends.mps.is_available():
            LOG.warning('当前环境无法使用 MPS，姿态识别和计分改用 CPU', extra={'terminal_message': True})
            device = 'cpu'
    mode = 'pose' if args.pipeline == 'pose' else args.analysis_mode
    profile = RunProfile(output, mode, device, args.schp_batch) if args.profile else None
    results = Results(output, profile)
    for program in (('ffprobe',) if args.replay_dir else ('ffmpeg', 'ffprobe')):
        if shutil.which(program) is None:
            raise RuntimeError(f'PATH 中缺少 {program}')
    config = ContactConfig(**json.loads((ROOT/'configs/demo15_contact.json').read_text(encoding='utf-8')))
    delete_sources = not (args.replay_dir or args.keep_source)
    reviewer = None
    if args.pipeline == 'pose':
        pose = load_pose_analyzer(ROOT, device, args.analysis_fps, 'demo16')
        reviewer = ReviewProcess(ROOT, device, config, profile, on_stage=on_stage)
        analyzer = PosePipeline(pose, args.analysis_fps, reviewer, results.publish,
                                delete_sources=delete_sources, profile=profile, cancelled=reviewer.cancelled,
                                on_stage=on_stage)
    else:
        analyzer = StreamAnalyzer(ROOT, args.device, config, results.publish,
                                  optimized=args.analysis_mode == 'optimized', profile=profile,
                                  batch_size=args.schp_batch, verify_batch=args.verify_batch,
                                  candidate_filter=args.candidate_filter == 'landing', scratch_dir=output,
                                  delete_sources=delete_sources)
    try:
        if args.replay_dir:
            clock = replay(args.replay_dir, args.stream_duration, analyzer, stop_requested, on_progress, on_segments)
        else:
            clock = run_capture(args, output, analyzer, results, stop_requested, on_progress, on_segments)
    finally:
        if reviewer is not None:
            analyzer.abort()
            reviewer.close()
    if profile is not None:
        profile.emit(dict(type='summary', media_seconds=clock.end, events=profile.events,
                          candidate_filter=args.candidate_filter), getattr(analyzer, 'cache', None))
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
            frames = tuple(clock.frames(path, probe_segment(path), duration_seconds))
            update(clock.end)
            if frames and on_segments is not None:
                on_segments(received=1)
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


def run_capture(args, output, analyzer, results, stop_requested=lambda: False, on_progress=None, on_segments=None):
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
                          on_segment_received=report_segment_received, notify_disconnect=pose_mode)
        capture.start()
        previous = signal.signal(signal.SIGINT, stop_capture)
        results.on_recorded = lambda count: update(recorded=count)
        if pose_mode:
            analyzer.on_queue = lambda count: update(processing=count)
        stop_logged = False
        try:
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
                analyzer.consume(segment)
                if on_segments is not None:
                    on_segments(completed=1)
            analyzer.finish()
            if capture.error is not None:
                raise RuntimeError(f'拉流失败：{capture.error}') from capture.error
        except (Exception, KeyboardInterrupt):
            LOG.warning('已发布的结果位于 %s，未清理的原始分段位于 %s', output, spool,
                        extra={'terminal_message': '分析中断，已发布的结果与未清理分段仍可恢复'})
            raise
        finally:
            results.on_recorded = None
            if pose_mode:
                analyzer.on_queue = None
            capture.stop()
            capture.wait()
            signal.signal(signal.SIGINT, previous)
    if not args.keep_source:
        shutil.rmtree(spool)
    return capture.clock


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
