"""Latest Demo16 processing phase for one scoring run."""
from contextlib import contextmanager
import json
import os
from threading import Lock
from uuid import UUID

import psutil


def progress_path(data, run_id):
    return data / '.terminal' / f'{run_id}.progress.json'


def active_algorithm_path(data):
    return data / '.terminal' / 'active-algorithm.json'


@contextmanager
def active_algorithm(data, run_id):
    path = active_algorithm_path(data)
    temporary = path.with_suffix('.tmp')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps({
            'run_id': run_id, 'pid': os.getpid(), 'created': psutil.Process().create_time(),
        }), encoding='utf-8')
        temporary.replace(path)
    except (OSError, psutil.Error):
        pass
    try:
        yield
    finally:
        for file in (path, temporary):
            try:
                file.unlink(missing_ok=True)
            except OSError:
                pass


def current_algorithm(data):
    marker = read_processing_progress(active_algorithm_path(data))
    if not marker:
        return None
    try:
        process = psutil.Process(marker['pid'])
        if process.create_time() != marker['created'] or process.status() == psutil.STATUS_ZOMBIE:
            return None
        run_id = str(UUID(marker['run_id']))
    except (KeyError, ValueError, TypeError, AttributeError, OSError, psutil.Error):
        return None
    progress = read_processing_progress(progress_path(data, run_id))
    stage = progress.get('stage') if isinstance(progress, dict) and progress.get('run_id') == run_id else None
    return {'run_id': run_id, 'stage': stage if isinstance(stage, str) else 'initializing'}


class ProcessingProgress:
    def __init__(self, path, run_id):
        self.path = path
        self.run_id = run_id
        self.lock = Lock()
        self.pose = ('pose_waiting', 0, 0)
        self.review = None
        self.waiting_reviews = self.active_reviews = 0
        self.metrics = {}
        self.saved = None

    def report(self, stage, processed=0, total=0):
        with self.lock:
            if stage.startswith('pose_'):
                self.pose = (stage, processed, total)
                if processed == 0 and self.review and self.review[0] == 'review_complete':
                    self.review = None
            elif stage == 'review_metrics':
                self.metrics = {**self.metrics, processed['device']: processed}
                self._save()
                return
            elif stage == 'review_queue':
                self.waiting_reviews, self.active_reviews = processed, total
                self._save()
                return
            else:
                self.review = (stage, processed, total)
            if self.saved is None or self._current()[0] != self.saved[0] or processed == 0:
                self._save()

    def _current(self):
        if self.active_reviews and (not self.review or self.review[0] == 'review_complete'):
            return 'review_waiting', 0, 0
        if self.review:
            return self.review
        if self.waiting_reviews:
            return 'clip_sealed', 0, 0
        return self.pose

    def publish(self):
        with self.lock:
            self._save()

    def _save(self):
        current = (*self._current(), self.waiting_reviews, self.active_reviews, self.pose, self.metrics)
        if current == self.saved:
            return
        stage, processed, total = current[:3]
        temporary = self.path.with_suffix('.tmp')
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps({
                'review_metrics': self.metrics,
                'waiting_reviews': self.waiting_reviews, 'active_reviews': self.active_reviews,
                'pose_processed': self.pose[1], 'pose_total': self.pose[2],
                'run_id': self.run_id, 'stage': stage, 'processed': processed, 'total': total,
            }), encoding='utf-8')
            temporary.replace(self.path)
            self.saved = current
        except OSError:
            # Progress display is supplementary to scoring.
            pass


def read_processing_progress(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
