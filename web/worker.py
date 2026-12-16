"""Run the Demo16 queue on one Windows host with exclusive access to the data directory."""
from contextlib import contextmanager
from io import BytesIO
import logging
import os
import shutil
import subprocess
import sys
from threading import Event, Lock, Thread
from time import sleep
from zipfile import BadZipFile

from .config import PROJECT, Settings
from .processing_progress import ProcessingProgress, active_algorithm, progress_path
from .run_log import RunTerminal, snapshot_path
from .sources import SourceUnavailable, Sources
from .store import DatabaseUnavailable, scoring_store

LOG = logging.getLogger('hawkeye.worker')
RUNTIME = PROJECT / 'runtime'
WEIGHTS = (
    'yolo11n-pose.pt', 'yolo26n-seg.pt',
    'models/yolo26n-depth.pt', 'models/exp-schp-201908261155-lip.pth',
)


class ScoringDeviceUnavailable(RuntimeError):
    pass


@contextmanager
def worker_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.worker.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def browser_video(source, destination):
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix('.tmp.mp4')
    try:
        subprocess.run(
            ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(source), '-map', '0:v:0',
             '-an', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-preset', 'veryfast',
             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)],
            check=True, timeout=180, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def import_results(store, run_id, directory):
    from openpyxl import load_workbook

    workbook_path = directory / '成绩.xlsx'
    if not workbook_path.is_file():
        return
    # Close the Windows file handle before parsing the snapshot so the writer can replace it.
    with BytesIO(workbook_path.read_bytes()) as data:
        workbook = load_workbook(data, read_only=True, data_only=True)
        try:
            rows = list(workbook.active.iter_rows(min_row=2, values_only=True))
        finally:
            workbook.close()
    if not rows:
        return
    imported = store.landing_ids(run_id)
    for sequence, row in enumerate(rows, start=1):
        athlete, seconds, score, status, original = row
        if sequence in imported:
            continue
        expected = f'#{sequence:05d}'
        if athlete != expected or original != expected + '.mp4':
            raise ValueError('计分工作簿中的片段编号无效')
        video = directory / 'browser' / f'{sequence:05d}.mp4'
        if not video.is_file():
            browser_video(directory / original, video)
        store.publish(run_id, sequence, seconds, score, status)


def run_engine(settings, run, stop, progress, segments, on_stage):
    if stop.is_set():
        return
    scoring_input = Sources(settings).scoring_input()
    if any(not (RUNTIME / name).is_file() for name in WEIGHTS):
        raise ValueError('缺少 Demo16 推理权重')
    if not all(shutil.which(command) for command in ('ffmpeg', 'ffprobe')):
        raise ValueError('PATH 中缺少 FFmpeg 或 ffprobe')

    scripts = str(RUNTIME / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import run_demo16
    from src.landing_detection.rknn import RKNNError

    source = scoring_input.rtsp if scoring_input.replay is None else 'rtsp://localhost/replay'
    duration = run['duration_seconds']
    options = ['--rtsp-url', source, '--device', settings.device, '--pipeline', 'pose',
               '--stream-duration', str(duration) if duration is not None else 'false',
               '--output', str(settings.run_dir(run['id']))]
    if scoring_input.replay is not None:
        options.extend(['--replay-dir', str(scoring_input.replay)])
    if settings.review_device:
        options.extend(['--review-device', settings.review_device])
    if settings.profile:
        options.append('--profile')
    options.extend(['--review-schp-batch', settings.review_schp_batch])
    if settings.drain_on_pose_device:
        options.append('--drain-on-pose-device')
    if settings.rknn_pose_model is not None:
        options.extend(['--rknn-pose-model', str(settings.rknn_pose_model)])
    LOG.info('Demo16 正在启动%s', 'TS 回放' if scoring_input.replay is not None else 'RTSP 拉流',
             extra={'terminal_message': True})
    with active_algorithm(settings.data, run['id']):
        try:
            run_demo16.run(run_demo16.parse_args(options), stop_requested=stop.is_set,
                           on_progress=progress, on_segments=segments, on_stage=on_stage)
        except RKNNError as error:
            raise ScoringDeviceUnavailable(str(error)) from error


def execute(store, settings, run):
    terminal = RunTerminal(snapshot_path(settings.data, run['id']))
    loggers = (logging.getLogger('demo16'), LOG)
    for logger in loggers:
        logger.addHandler(terminal)
    try:
        terminal.add('Worker 已领取运行，正在准备 Demo16')
        terminal.publish()
        execute_run(store, settings, run, terminal)
    except BaseException:
        terminal.publish()
        raise
    finally:
        for logger in loggers:
            logger.removeHandler(terminal)
        terminal.close()


def execute_run(store, settings, run, terminal):
    run_id = run['id']
    directory = settings.run_dir(run_id)
    processing = ProcessingProgress(progress_path(settings.data, run_id), run_id)
    stop, done = Event(), Event()
    lock = Lock()
    media_seconds = 0.0
    received_segments = started_segments = completed_segments = 0
    reported = (media_seconds, 0, 0, 0)

    def received(seconds, _queued):
        nonlocal media_seconds
        with lock:
            media_seconds = seconds

    def segments(*, received=0, started=0, completed=0):
        nonlocal received_segments, started_segments, completed_segments
        with lock:
            received_segments += received
            started_segments += started
            completed_segments += completed

    def send_progress():
        nonlocal reported
        with lock:
            snapshot = (media_seconds, received_segments - started_segments,
                        received_segments - completed_segments, completed_segments)
        if snapshot != reported:
            seconds, _, pending, completed = snapshot
            terminal.add(f'已接收 {seconds:.2f} 秒，总片段 {pending + completed} 段，'
                         f'片段处理队列 {pending} 段，已识别视频 {completed} 段')
            reported = snapshot
        if store.progress(run_id, *snapshot):
            stop.set()

    def monitor():
        stopping = False
        while not done.wait(1):
            processing.publish()
            try:
                send_progress()
            except DatabaseUnavailable:
                LOG.warning('运行 %s 暂时无法同步进度', run_id)
            if stop.is_set() and not stopping:
                terminal.add('已收到停止请求，正在处理已接收画面')
                stopping = True
            terminal.publish()

    # Import and transcode separately so a slow video never delays the stop signal.
    def publisher():
        last_modified = None
        workbook = directory / '成绩.xlsx'
        while not done.wait(2):
            try:
                if not workbook.is_file():
                    continue
                modified = workbook.stat().st_mtime_ns
                if modified != last_modified:
                    import_results(store, run_id, directory)
                    last_modified = modified
            except (DatabaseUnavailable, OSError, ValueError, BadZipFile, subprocess.SubprocessError):
                LOG.warning('运行 %s 的部分成绩尚未导入，稍后重试', run_id)
                terminal.add('部分成绩尚未导入，稍后重试', 'WARNING')

    with_database_retry(send_progress)
    threads = [Thread(target=monitor, name='run-status'), Thread(target=publisher, name='clip-publisher')]
    for thread in threads:
        thread.start()
    status, message = 'completed', None
    try:
        run_engine(settings, run, stop, received, segments, processing.report)
    except (KeyboardInterrupt, Exception) as error:
        # Paths and RTSP credentials may appear in decoder exception details.
        LOG.error('运行 %s 计分退出 (%s)', run_id, type(error).__name__)
        status = 'failed'
        if isinstance(error, (SourceUnavailable, ScoringDeviceUnavailable)) or (type(error) is ValueError and str(error) in (
            '缺少 Demo16 推理权重', 'PATH 中缺少 FFmpeg 或 ffprobe',
        )):
            message = str(error)
        else:
            message = '计分流程中断，请检查工作进程日志及视频来源'
        terminal.add(message, 'ERROR')
    finally:
        done.set()
        for thread in threads:
            thread.join()
        terminal.publish()
        processing.publish()

    with_database_retry(send_progress)
    terminal.add('正在检查成绩与回放文件')
    terminal.publish()
    try:
        with_database_retry(lambda: import_results(store, run_id, directory))
    except (OSError, ValueError, BadZipFile, subprocess.SubprocessError):
        status, message = 'failed', '部分片段转换失败，可从运行目录检查原始视频及 Excel'
        terminal.add(message, 'ERROR')
        terminal.publish()
    terminal.add('成绩与回放检查结束')
    terminal.publish()
    with_database_retry(lambda: store.finish(run_id, status, message))


def with_database_retry(operation):
    while True:
        try:
            return operation()
        except DatabaseUnavailable:
            LOG.warning('SQL Server 暂不可用，5 秒后重试')
            sleep(5)


def recover(store, settings):
    for run in with_database_retry(store.interrupted):
        run_id = run['id']
        message = '工作进程重启，已导入可恢复的成绩'
        try:
            with_database_retry(lambda: import_results(store, run_id, settings.run_dir(run_id)))
        except (OSError, ValueError, BadZipFile, subprocess.SubprocessError):
            message = '工作进程重启，部分记录需从运行目录恢复'
        with_database_retry(lambda: store.finish(run_id, 'interrupted', message))



def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    settings = Settings.from_env()
    if not settings.connection:
        raise SystemExit('未配置 HAWKEYE_POSTGRES_URL 或 HAWKEYE_SQL_CONNECTION')
    store = scoring_store(settings.connection)
    if 'YOLO_CONFIG_DIR' not in os.environ:
        os.environ['YOLO_CONFIG_DIR'] = str(settings.data / '.ultralytics')
    with worker_lock(settings.data):
        recover(store, settings)
        LOG.info('Demo16 工作进程已启动')
        while True:
            if run := with_database_retry(store.claim):
                execute(store, settings, run)
            else:
                sleep(1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        LOG.info('Demo16 工作进程已退出')
