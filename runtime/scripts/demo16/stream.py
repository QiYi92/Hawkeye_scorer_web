"""Capture independent, closed RTSP segments and attach decoded media timestamps."""
from dataclasses import dataclass, field
from contextlib import nullcontext
import csv
from fractions import Fraction
import json
import logging
import os
from math import isfinite
from pathlib import Path
from queue import Queue
import shutil
import signal
import subprocess
import threading
from time import perf_counter

import cv2

LOG = logging.getLogger('demo16')
RTSP_TIMEOUT_US = 5_000_000
MAX_FRAME_GAP = .4
SHOT_END = object()


@dataclass(frozen=True)
class VideoFrame:
    path: Path
    index: int
    time: float
    fps: float
    size: tuple[int, int]
    discontinuity: bool
    timestamp_source: str
    segment_ready: float | None = field(default=None, compare=False)


def capture_command(url, destination):
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'warning',
               '-fflags', '+genpts+discardcorrupt',
               '-err_detect', 'explode',
               '-f', 'rtsp', '-rtsp_transport', 'tcp', '-protocol_whitelist', 'tcp,rtp',
               '-timeout', str(RTSP_TIMEOUT_US),
               '-i', url, '-map', '0:v:0']
    return command + [
        # Camera HEVC can use open GOPs and leave the initial RTP PTS unset.
        # Closed, lossless segments keep the decoded frames independently readable.
        '-vf', 'select=key+selected_n,setpts=PTS-STARTPTS',
        # FFmpeg 5.1 uses -1 to select the source time base.
        '-fps_mode', 'passthrough', '-enc_time_base', '-1',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-qp', '0',
        '-force_key_frames', 'expr:gte(t,n_forced*2)',
        '-f', 'segment', '-segment_time', '2', '-segment_format', 'mpegts',
        '-segment_list_type', 'csv', '-segment_list_flags', '+live',
        '-segment_list', 'pipe:1', str(destination/'%08d.ts'),
    ]


def read_images(frames, *, profile=None, stage='review_decode'):
    """Decode requested frames in sequence, opening each source segment once."""
    cap = None
    path = None
    next_index = 0
    try:
        for ref in frames:
            with profile.stage(stage) if profile is not None else nullcontext():
                if ref.path != path or ref.index < next_index:
                    if cap is not None:
                        cap.release()
                    path = ref.path
                    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
                    next_index = 0
                while next_index <= ref.index:
                    ok, image = cap.read()
                    if not ok:
                        raise RuntimeError(f'解码失败：{path} 第 {next_index} 帧')
                    next_index += 1
            if (image.shape[1], image.shape[0]) != ref.size:
                raise RuntimeError(f'视频尺寸与帧信息不符：{path} 第 {ref.index} 帧')
            yield image
    finally:
        if cap is not None:
            cap.release()


def probe_segment(path):
    command = [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
        '-show_entries', 'frame=best_effort_timestamp_time,width,height:stream=avg_frame_rate,r_frame_rate',
        '-of', 'json', str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
    if result.stderr:
        raise ValueError(result.stderr.strip())
    return json.loads(result.stdout)


def numeric(value):
    try:
        value = float(value)
        return value if isfinite(value) else None
    except (ValueError, TypeError):
        return None


def nominal_fps(streams):
    for stream in streams:
        for key in ('avg_frame_rate', 'r_frame_rate'):
            try:
                value = float(Fraction(stream.get(key, '0')))
            except (ValueError, ZeroDivisionError, TypeError):
                continue
            if 0 < value <= 240:
                return value
    return None


class MediaClock:
    """Count received video duration, excluding gaps and reconnect delays."""

    def __init__(self):
        self.end = 0.
        self.previous_time = self.previous_pts = self.previous_size = None
        self.fps = None

    def discontinuity(self):
        self.previous_time = self.previous_pts = self.previous_size = None
        self.fps = None

    def frames(self, path, probe, limit, *, segment_ready=None):
        items = probe.get('frames', [])
        pts = [numeric(item.get('best_effort_timestamp_time')) for item in items]
        deltas = [b - a for a, b in zip(pts, pts[1:])
                  if a is not None and b is not None and 0 < b - a <= MAX_FRAME_GAP]
        if deltas:
            deltas.sort()
            self.fps = 1 / deltas[len(deltas)//2]
        self.fps = self.fps or nominal_fps(probe.get('streams', []))
        if items and not self.fps:
            raise ValueError('无法从视频时间戳或流信息确定帧率')
        for i, (item, raw) in enumerate(zip(items, pts)):
            size = (item['width'], item['height'])
            delta = raw - self.previous_pts if raw is not None and self.previous_pts is not None else None
            broken = (self.previous_time is None or size != self.previous_size
                      or (delta is not None and not 0 < delta <= MAX_FRAME_GAP))
            time = self.end if broken else self.previous_time + (delta if delta is not None else 1/self.fps)
            if limit is not None and time >= limit - 1e-6:
                self.end = float(limit)
                break
            yield VideoFrame(path, i, time, self.fps, size, broken,
                             'source_pts' if raw is not None else 'fps_increment_fallback', segment_ready)
            self.end = time + 1/self.fps
            if limit is not None:
                self.end = min(self.end, limit)
            self.previous_time, self.previous_pts, self.previous_size = time, raw, size


class Capture:
    """Let FFmpeg keep receiving while Demo15 consumes the disk-backed queue."""

    def __init__(self, url, destination, limit, *, on_received=None, on_segment_received=None,
                 notify_disconnect=False, profile=None):
        self.url = url
        self.destination = destination
        self.limit = limit
        self.on_received = on_received
        self.on_segment_received = on_segment_received
        self.notify_disconnect = notify_disconnect
        self.profile = profile
        self.finished_at = None
        self.queue = Queue()
        self.clock = MediaClock()
        self.process = None
        self.error = None
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name='RTSP capture')

    def start(self):
        self.destination.mkdir()
        self.thread.start()

    def stop(self):
        if self.stopping.is_set():
            return
        self.stopping.set()
        process = self.process
        if process is not None:
            self._quit(process)

    def wait(self):
        self.thread.join(timeout=8)
        if self.thread.is_alive():
            process = self.process
            if process is not None:
                process.kill()
            self.thread.join()

    @staticmethod
    def _quit(process):
        # FFmpeg flushes the final segment on interactive quit. A signal also
        # interrupts setup when its command loop has yet to open.
        try:
            process.stdin.write('q\n')
            process.stdin.flush()
        except (OSError, ValueError):
            pass
        if process.poll() is None:
            # On Windows SIGTERM uses TerminateProcess. Give FFmpeg time to
            # handle its interactive quit and seal the current segment first.
            if os.name != 'nt':
                try:
                    process.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
            watchdog = threading.Timer(8, process.kill)
            watchdog.daemon = True
            watchdog.start()

    def _run(self):
        delay = 1
        connection = 0
        try:
            while not self.stopping.is_set():
                remaining = self.limit - self.clock.end if self.limit is not None else None
                if remaining is not None and remaining <= 1e-6:
                    break
                self._check_space()
                self.clock.discontinuity()
                destination = self.destination/f'{connection:05d}'
                destination.mkdir()
                before = self.clock.end
                status = self._capture_connection(destination)
                if self.stopping.is_set() or (self.limit is not None and self.clock.end >= self.limit - 1e-6):
                    break
                if self.notify_disconnect:
                    self.queue.put(SHOT_END)
                if self.clock.end > before:
                    delay = 1
                LOG.warning('RTSP 中断（FFmpeg %s），%s 秒后重连，已接收 %.1f 秒', status, delay, self.clock.end,
                            extra={'terminal_message': True})
                self.stopping.wait(delay)
                delay = min(delay * 2, 10)
                connection += 1
        except Exception as error:
            self.error = error
        finally:
            self.finished_at = perf_counter()
            self.queue.put(None)

    def _capture_connection(self, destination):
        if self.stopping.is_set():
            return 0
        process = subprocess.Popen(capture_command(self.url, destination),
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   text=True, start_new_session=os.name != 'nt')
        self.process = process
        reached_limit = False
        try:
            if self.stopping.is_set():
                self._quit(process)
            for row in csv.reader(process.stdout):
                if len(row) != 3:
                    raise RuntimeError('FFmpeg 分段清单格式错误')
                path = destination/Path(row[0]).name
                if reached_limit:
                    path.unlink(missing_ok=True)
                    continue
                segment_ready = perf_counter()
                try:
                    with self.profile.stage('segment_probe') if self.profile is not None else nullcontext():
                        probe = probe_segment(path)
                    frames = tuple(self.clock.frames(path, probe, self.limit, segment_ready=segment_ready))
                except (ValueError, KeyError, subprocess.SubprocessError) as error:
                    LOG.warning('分段无法完整解码，轨迹在此断开：%s（%s）', path, error,
                                extra={'terminal_message': '视频分段无法完整解码，当前轨迹已断开'})
                    self.clock.discontinuity()
                    if self.notify_disconnect:
                        self.queue.put(SHOT_END)
                    continue
                if frames:
                    if self.on_segment_received is not None:
                        self.on_segment_received()
                    self.queue.put(frames)
                if self.on_received is not None:
                    self.on_received(self.clock.end, self.queue.qsize())
                if self.limit is not None and self.clock.end >= self.limit - 1e-6:
                    reached_limit = True
                    LOG.info('已达到 %d 秒读取范围，停止拉流并处理队列', self.limit,
                             extra={'terminal_message': True})
                    self.stop()
                self._check_space()
            return process.wait(timeout=10)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            self.process = None

    def _check_space(self):
        if shutil.disk_usage(self.destination).free < 256 * 1024**2:
            raise RuntimeError('磁盘剩余空间不足，停止接收新画面')
