"""Per-window runtime counters and reproducible event diagnostics."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

from .inference import InferenceStats

try:
    import resource
except ImportError:
    resource = None


class RunProfile:
    def __init__(self, directory, mode, device, batch_size):
        self.path = Path(directory)/'timing.jsonl'
        self.stats = InferenceStats()
        self.mode = mode
        self.device = device
        self.batch_size = batch_size
        self.started = self.first_result = None
        self.events = []
        self.reviews = []
        self.lock = Lock()

    def start(self):
        if self.started is None:
            self.started = perf_counter()

    @contextmanager
    def stage(self, key):
        started = perf_counter()
        try:
            yield
        finally:
            self.add_times({key: perf_counter() - started})

    def add_times(self, timings, *, calls=None):
        with self.lock:
            for key, seconds in timings.items():
                self.stats.seconds[key] += seconds
            if calls is not None:
                self.stats.calls.update(calls)

    def emit(self, record, cache=None):
        stats = self.stats
        peak = None
        if resource is not None:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != 'darwin':
                peak *= 1024
        record = dict(record, reviews=self.reviews, mode=self.mode, device=self.device, schp_batch=self.batch_size,
                      elapsed_seconds=perf_counter()-self.started if self.started is not None else 0.,
                      first_result_seconds=self.first_result, calls=dict(stats.calls), hits=dict(stats.hits),
                      stage_seconds=dict(stats.seconds), peak_rss_bytes=peak,
                      peak_cache_bytes=cache.peak if cache is not None else 0)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')

    def published(self, signature):
        if self.first_result is None:
            self.first_result = perf_counter() - self.started
        self.events.append(signature)
