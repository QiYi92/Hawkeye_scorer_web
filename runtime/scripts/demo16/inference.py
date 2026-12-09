"""Reuse only model outputs whose inputs are independent of the analysis window."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np


CACHE_LIMIT = 1280 * 1024**2


@dataclass
class InferenceStats:
    calls: Counter = field(default_factory=Counter)
    hits: Counter = field(default_factory=Counter)
    seconds: dict = field(default_factory=lambda: defaultdict(float))

    def invoke(self, stage, operation):
        started = perf_counter()
        try:
            return operation()
        finally:
            self.calls[stage] += 1
            self.seconds[stage] += perf_counter() - started


class EvidenceCache:
    """Keep the newest source frames, including during a pass over old misses."""

    def __init__(self, limit=CACHE_LIMIT):
        self.limit = limit
        self.frames = {}
        self.bytes = self.peak = 0

    def get(self, ref, key):
        return self.frames.get(ref, {}).get(key)

    def store(self, ref, key, value):
        if value.nbytes > self.limit or self.get(ref, key) is not None:
            return
        while self.bytes + value.nbytes > self.limit:
            oldest = min(self.frames, key=lambda frame: frame.time)
            if oldest.time >= ref.time:
                return
            self._drop(oldest)
        saved = np.array(value, copy=True, order='C')
        saved.setflags(write=False)
        self.frames.setdefault(ref, {})[key] = saved
        self.bytes += saved.nbytes
        self.peak = max(self.peak, self.bytes)

    def _drop(self, ref):
        self.bytes -= sum(value.nbytes for value in self.frames.pop(ref).values())

    def discard_before(self, time):
        for ref in list(self.frames):
            if ref.time < time:
                self._drop(ref)

    def clear(self):
        self.frames.clear()
        self.bytes = 0


class FrameInference:
    def __init__(self, ref, frame, stats, cache, batch_size=1, verify_batch=False):
        self.ref = ref
        self.frame = frame
        self.stats = stats
        self.cache = cache
        self.batch_size = batch_size
        self.verify_batch = verify_batch

    def depth(self, predict):
        return self._get(('depth',), 'depth', predict)

    def parser(self, parser, stage, prefetched=None):
        return CropParser(self, parser, stage, prefetched)

    def _crop_key(self, crop):
        # Callers pass rectangular views of this exact source image.
        if (crop.size == 0 or crop.dtype != self.frame.dtype or crop.shape[2:] != self.frame.shape[2:]
                or crop.strides != self.frame.strides or not np.shares_memory(crop, self.frame)):
            return None
        offset = crop.ctypes.data - self.frame.ctypes.data
        y, col = divmod(offset, self.frame.strides[0])
        if col % self.frame.strides[1]:
            return None
        x = col // self.frame.strides[1]
        h, w = crop.shape[:2]
        return ('schp', x, y, x + w, y + h)

    def _get(self, key, stage, compute):
        if self.cache is not None and key is not None:
            value = self.cache.get(self.ref, key)
            if value is not None:
                self.stats.hits[stage] += 1
                return value
        value = self.stats.invoke(stage, compute)
        if self.cache is not None and key is not None:
            self.cache.store(self.ref, key, value)
        return value

    def prefetch(self, parser, crops):
        if self.batch_size == 1 or self.cache is None or not hasattr(parser, 'parse_batch'):
            return {}
        unique = {}
        for crop in crops:
            key = self._crop_key(crop)
            if key is not None and self.cache.get(self.ref, key) is None:
                unique.setdefault(key, crop)
        requests = list(unique.items())
        prefetched = {}
        for i in range(0, len(requests) - 1, self.batch_size):
            chunk = requests[i:i + self.batch_size]
            if len(chunk) < 2:
                break
            images = [crop for _, crop in chunk]
            try:
                masks = self.stats.invoke('schp_batch', lambda: parser.parse_batch(images))
            except (NotImplementedError, RuntimeError):
                self.stats.calls['schp_batch_fallback'] += 1
                if self.verify_batch:
                    raise
                return prefetched
            self.stats.calls['schp_batch_crops'] += len(images)
            for (key, crop), mask in zip(chunk, masks, strict=True):
                if self.verify_batch and not np.array_equal(mask, parser.parse(crop)):
                    raise ValueError(f'SCHP 批量结果与单帧不同：{self.ref.path.name} 第 {self.ref.index} 帧 {key[1:]}')
                self.cache.store(self.ref, key, mask)
                prefetched[key] = mask
        return prefetched


class CropParser:
    def __init__(self, inference, parser, stage, prefetched=None):
        self.inference = inference
        self.parser = parser
        self.stage = stage
        self.prefetched = prefetched or {}

    def parse(self, crop):
        key = self.inference._crop_key(crop) if self.inference.cache is not None else None
        if key in self.prefetched:
            return self.prefetched[key]
        return self.inference._get(key, self.stage, lambda: self.parser.parse(crop))
