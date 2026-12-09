"""Per-window runtime counters and reproducible event diagnostics."""
from contextlib import contextmanager
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

from .inference import InferenceStats


class RunProfile:
    def __init__(self, directory, mode, device, batch_size):
        self.path = Path(directory)/'timing.jsonl'
        self.stats = InferenceStats()
        self.mode = mode
        self.device = device
        self.batch_size = batch_size
        self.started = self.first_result = None
        self.events = []

    def start(self):
        if self.started is None:
            self.started = perf_counter()

    @contextmanager
    def stage(self, key):
        started = perf_counter()
        try:
            yield
        finally:
            self.stats.seconds[key] += perf_counter() - started

    def emit(self, record, cache=None):
        stats = self.stats
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != 'darwin':
            peak *= 1024
        record = dict(record, mode=self.mode, device=self.device, schp_batch=self.batch_size,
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
