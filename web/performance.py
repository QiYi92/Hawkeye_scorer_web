"""One sampler per Web service, with bounded live and aggregate history."""
from collections import deque
from contextlib import closing
import logging
import sqlite3
import threading
import time

import psutil

from .performance_gpu import GPUReader
from .performance_npu import NPUReader
from .processing_progress import current_algorithm, progress_path, read_processing_progress

METRICS = ('cpu', 'gpu', 'memory', 'vram', 'npu')
DEVICE_METRICS = ('gpu', 'vram', 'vram-used')
PERIODS = {'minute': (60, 1440), 'hour': (3600, 24)}
ALGORITHM_RETENTION = 24 * 3600
ALGORITHM_PAGE_SIZE = 60
ALGORITHM_SAMPLE_INTERVAL = 10
LOG = logging.getLogger(__name__)


def memory_percent(used, total):
    return min(100, round(100 * used / total, 1)) if used is not None and total else None


class PerformanceMonitor:
    def __init__(self, path):
        self.path = path
        self.samples = deque(maxlen=60)
        self.guard = threading.Lock()
        self.stopping = threading.Event()
        self.thread = None
        self.gpu_label = '等待 GPU 采样'
        self.hardware = {'cpu_model': '', 'memory_used_bytes': None, 'memory_total_bytes': None, 'gpus': [], 'npu': None}
        self.storage_available = True

    def start(self):
        self.stopping.clear()
        self.thread = threading.Thread(target=self._collect, name='host-performance', daemon=True)
        self.thread.start()

    def stop(self):
        self.stopping.set()
        if self.thread is not None:
            self.thread.join(timeout=3)

    def _collect(self):
        gpu = GPUReader()
        npu = NPUReader()
        pending = deque(maxlen=60)
        psutil.cpu_percent(interval=None)
        try:
            next_slot = int(time.time()) + 1
            while not self.stopping.wait(max(0, next_slot + .1 - time.time())):
                # Anchor the timestamp and next deadline at acquisition. GPU and
                # storage latency can vary without moving samples between slots.
                slot = int(time.time())
                if slot < next_slot:
                    next_slot = slot + 1
                    continue
                next_slot = slot + 1
                # Persist algorithm samples on the same clock grid across service restarts.
                algorithm = current_algorithm(self.path.parent) if slot % ALGORITHM_SAMPLE_INTERVAL == 0 else None
                try:
                    cpu = psutil.cpu_percent(interval=None)
                    memory = psutil.virtual_memory()
                except (OSError, psutil.Error):
                    cpu = memory = None
                devices, label = gpu.read_devices()
                accelerator = npu.read()
                vram = [(device['used_bytes'], device['total_bytes']) for device in devices
                        if device['used_bytes'] is not None and device['total_bytes']]
                sample = dict(at=slot, cpu=cpu, memory=memory.percent if memory else None,
                              ram_used=memory.total - memory.available if memory else None,
                              gpu=max((device['usage'] for device in devices if device['usage'] is not None), default=None),
                              npu=accelerator['usage'] if accelerator else None,
                              vram=memory_percent(sum(used for used, _ in vram), sum(total for _, total in vram)),
                              algorithm=algorithm)
                for device in devices:
                    key = device['id']
                    sample[f'gpu:{key}'] = device['usage']
                    sample[f'vram:{key}'] = memory_percent(device['used_bytes'], device['total_bytes'])
                    sample[f'vram-used:{key}'] = device['used_bytes']
                if accelerator:
                    for core in accelerator['cores']:
                        sample[f"npu:{core['id']}"] = core['usage']
                with self.guard:
                    self.samples.append(sample)
                    self.gpu_label = label
                    self.hardware = {
                        'cpu_model': gpu.model, 'gpus': devices, 'npu': accelerator,
                        'memory_used_bytes': memory.total - memory.available if memory else None,
                        'memory_total_bytes': memory.total if memory else self.hardware['memory_total_bytes'],
                    }
                pending.append(sample)
                if len(pending) >= 5:
                    self._flush(pending)
        finally:
            self._flush(pending)
            gpu.close()

    def _flush(self, pending):
        if not pending:
            return
        try:
            self.save(pending, int(time.time()))
        except (OSError, sqlite3.Error):
            if self.storage_available:
                LOG.warning('本机性能历史暂时无法写入')
            self.storage_available = False
        else:
            self.storage_available = True
            pending.clear()

    def save(self, samples, now):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=.4)) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS utilization (
                span INTEGER NOT NULL, at INTEGER NOT NULL, metric TEXT NOT NULL,
                sum REAL NOT NULL, peak REAL NOT NULL, samples INTEGER NOT NULL,
                PRIMARY KEY (span, at, metric))''')
            db.execute('''CREATE TABLE IF NOT EXISTS algorithm_utilization (
                at INTEGER NOT NULL, run_id TEXT NOT NULL, stage TEXT NOT NULL,
                cpu REAL, gpu REAL, memory REAL, vram REAL, npu REAL, PRIMARY KEY (at, run_id))''')
            columns = {column[1] for column in db.execute('PRAGMA table_info(algorithm_utilization)')}
            for metric in ('vram', 'npu'):
                if metric not in columns:
                    db.execute(f'ALTER TABLE algorithm_utilization ADD COLUMN {metric} REAL')
            db.executemany('''INSERT OR IGNORE INTO algorithm_utilization
                (at, run_id, stage, cpu, gpu, memory, vram, npu) VALUES (?, ?, ?, ?, ?, ?, ?, ?)''', [
                (point['at'], point['algorithm']['run_id'], point['algorithm']['stage'],
                 point['cpu'], point['gpu'], point['memory'], point.get('vram'), point.get('npu'))
                for point in samples if point.get('algorithm')
            ])
            db.execute('DELETE FROM algorithm_utilization WHERE at <= ?', (now - ALGORITHM_RETENTION,))
            rows = [
                (width, point['at'] // width * width, metric, point[metric], point[metric], 1)
                for width, _ in PERIODS.values()
                for point in samples
                for metric in point
                if (metric in (*METRICS, 'ram_used') or metric.partition(':')[0] in (*DEVICE_METRICS, 'npu'))
                and point[metric] is not None
            ]
            db.executemany('''INSERT INTO utilization VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(span, at, metric) DO UPDATE SET
                sum = sum + excluded.sum, peak = max(peak, excluded.peak), samples = samples + excluded.samples''', rows)
            for width, count in PERIODS.values():
                first = now // width * width - (count - 1) * width
                db.execute('DELETE FROM utilization WHERE span = ? AND at < ?', (width, first))

    def history(self, width, count, end=None, metrics=METRICS):
        last = (int(time.time()) if end is None else end) // width * width
        first = last - (count - 1) * width
        entries = {at: {'at': at, **dict.fromkeys(metrics)} for at in range(first, last + 1, width)}
        if self.path.is_file():
            with closing(sqlite3.connect(self.path, timeout=.4)) as db:
                for at, metric, mean, peak in db.execute(
                    'SELECT at, metric, sum / samples, peak FROM utilization WHERE span = ? AND at BETWEEN ? AND ?',
                    (width, first, last),
                ):
                    if metric not in entries[at]:
                        continue
                    entries[at][metric] = {'mean': round(mean, 1), 'peak': round(peak, 1)}
        return list(entries.values())

    def algorithm_history(self, page, until=None):
        now = int(time.time())
        end = now if until is None else min(until, now)
        bounds = now - ALGORITHM_RETENTION, end
        result = {'rows': [], 'pages': 0, 'until': end}
        if not self.path.is_file():
            return result
        with closing(sqlite3.connect(self.path, timeout=.4)) as db:
            db.row_factory = sqlite3.Row
            if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'algorithm_utilization'").fetchone() is None:
                return result
            count = db.execute('SELECT count(*) FROM algorithm_utilization WHERE at > ? AND at <= ?', bounds).fetchone()[0]
            result['pages'] = (count + ALGORITHM_PAGE_SIZE - 1) // ALGORITHM_PAGE_SIZE
            rows = db.execute('''SELECT * FROM algorithm_utilization
                WHERE at > ? AND at <= ? ORDER BY at DESC, run_id DESC LIMIT ? OFFSET ?''',
                (*bounds, ALGORITHM_PAGE_SIZE, (page - 1) * ALGORITHM_PAGE_SIZE))
            result['rows'] = [dict(row) for row in rows]
        return result

    def live(self, span):
        now = int(time.time())
        with self.guard:
            hardware = self.hardware
            device_ids = [device['id'] for device in hardware['gpus']]
            npu_cores = hardware['npu']['cores'] if hardware['npu'] else ()
            metrics = (*METRICS, 'ram_used', *(f'{kind}:{key}' for key in device_ids for kind in DEVICE_METRICS),
                       *(f"npu:{core['id']}" for core in npu_cores))
            samples = [{key: point.get(key) for key in ('at', *metrics)} for point in self.samples]
            label = self.gpu_label
        latest = next((point for point in reversed(samples) if 0 <= now - point['at'] <= 4), None)
        result = {'latest': latest, 'gpu_label': label, 'hardware': hardware, 'now': now, 'history_available': self.storage_available}
        active = current_algorithm(self.path.parent)
        if active:
            progress = read_processing_progress(progress_path(self.path.parent, active['run_id']))
            if isinstance(progress, dict) and progress.get('run_id') == active['run_id']:
                result['review_metrics'] = progress.get('review_metrics', {})
        if span == 'second':
            by_time = {point['at']: point for point in samples}
            result['points'] = [by_time.get(at, {'at': at, **dict.fromkeys(metrics)}) for at in range(now - 59, now + 1)]
        else:
            width, count = (60, 60) if span == 'minute' else PERIODS['hour']
            try:
                result['points'] = self.history(width, count, now, metrics)
            except (OSError, sqlite3.Error):
                result['history_available'] = False
                result['points'] = []
        return result
