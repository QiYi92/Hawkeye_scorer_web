"""One sampler per Web service, with bounded live and aggregate history."""
from collections import deque
from contextlib import closing
import logging
import sqlite3
import threading
import time

import psutil

from .performance_gpu import GPUReader
from .processing_progress import current_algorithm

METRICS = ('cpu', 'gpu', 'memory')
PERIODS = {'minute': (60, 1440), 'hour': (3600, 24)}
ALGORITHM_RETENTION = 24 * 3600
ALGORITHM_PAGE_SIZE = 60
ALGORITHM_SAMPLE_INTERVAL = 10
LOG = logging.getLogger(__name__)


class PerformanceMonitor:
    def __init__(self, path):
        self.path = path
        self.samples = deque(maxlen=60)
        self.guard = threading.Lock()
        self.stopping = threading.Event()
        self.thread = None
        self.gpu_label = '等待 GPU 采样'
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
                    memory = psutil.virtual_memory().percent
                except (OSError, psutil.Error):
                    cpu = memory = None
                gpu_use, label = gpu.read()
                sample = dict(zip(METRICS, (cpu, gpu_use, memory), strict=True), at=slot, algorithm=algorithm)
                with self.guard:
                    self.samples.append(sample)
                    self.gpu_label = label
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
                cpu REAL, gpu REAL, memory REAL, PRIMARY KEY (at, run_id))''')
            db.executemany('INSERT OR IGNORE INTO algorithm_utilization VALUES (?, ?, ?, ?, ?, ?)', [
                (point['at'], point['algorithm']['run_id'], point['algorithm']['stage'],
                 point['cpu'], point['gpu'], point['memory'])
                for point in samples if point.get('algorithm')
            ])
            db.execute('DELETE FROM algorithm_utilization WHERE at <= ?', (now - ALGORITHM_RETENTION,))
            rows = [
                (width, point['at'] // width * width, metric, point[metric], point[metric], 1)
                for width, _ in PERIODS.values()
                for point in samples
                for metric in METRICS
                if point[metric] is not None
            ]
            db.executemany('''INSERT INTO utilization VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(span, at, metric) DO UPDATE SET
                sum = sum + excluded.sum, peak = max(peak, excluded.peak), samples = samples + excluded.samples''', rows)
            for width, count in PERIODS.values():
                first = now // width * width - (count - 1) * width
                db.execute('DELETE FROM utilization WHERE span = ? AND at < ?', (width, first))

    def history(self, width, count, end=None):
        last = (int(time.time()) if end is None else end) // width * width
        first = last - (count - 1) * width
        entries = {at: {'at': at, **dict.fromkeys(METRICS)} for at in range(first, last + 1, width)}
        if self.path.is_file():
            with closing(sqlite3.connect(self.path, timeout=.4)) as db:
                for at, metric, mean, peak in db.execute(
                    'SELECT at, metric, sum / samples, peak FROM utilization WHERE span = ? AND at BETWEEN ? AND ?',
                    (width, first, last),
                ):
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
            rows = db.execute('''SELECT at, run_id, stage, cpu, gpu, memory FROM algorithm_utilization
                WHERE at > ? AND at <= ? ORDER BY at DESC, run_id DESC LIMIT ? OFFSET ?''',
                (*bounds, ALGORITHM_PAGE_SIZE, (page - 1) * ALGORITHM_PAGE_SIZE))
            result['rows'] = [dict(row) for row in rows]
        return result

    def live(self, span):
        now = int(time.time())
        with self.guard:
            samples = [{key: point[key] for key in ('at', *METRICS)} for point in self.samples]
            label = self.gpu_label
        latest = next((point for point in reversed(samples) if 0 <= now - point['at'] <= 4), None)
        result = {'latest': latest, 'gpu_label': label, 'now': now, 'history_available': self.storage_available}
        if span == 'second':
            by_time = {point['at']: point for point in samples}
            result['points'] = [by_time.get(at, {'at': at, **dict.fromkeys(METRICS)}) for at in range(now - 59, now + 1)]
        else:
            width, count = (60, 60) if span == 'minute' else PERIODS['hour']
            try:
                result['points'] = self.history(width, count, now)
            except (OSError, sqlite3.Error):
                result['history_available'] = False
                result['points'] = []
        return result
