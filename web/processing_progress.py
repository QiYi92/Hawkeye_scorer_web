"""Latest Demo16 processing phase for one scoring run."""
import json
from threading import Lock


def progress_path(data, run_id):
    return data / '.terminal' / f'{run_id}.progress.json'


class ProcessingProgress:
    def __init__(self, path, run_id):
        self.path = path
        self.run_id = run_id
        self.lock = Lock()
        self.pose = ('pose_waiting', 0, 0)
        self.review = None
        self.waiting_reviews = 0
        self.saved = None

    def report(self, stage, processed=0, total=0):
        with self.lock:
            if stage.startswith('pose_'):
                self.pose = (stage, processed, total)
                if processed == 0 and self.review and self.review[0] == 'review_complete':
                    self.review = None
            elif stage == 'clip_sealed':
                self.waiting_reviews += 1
            else:
                if stage == 'review_waiting':
                    self.waiting_reviews = max(0, self.waiting_reviews - 1)
                self.review = (stage, processed, total)
            if self.saved is None or self._current()[0] != self.saved[0] or processed == 0:
                self._save()

    def _current(self):
        if self.review:
            return self.review
        if self.waiting_reviews:
            return 'clip_sealed', 0, 0
        return self.pose

    def publish(self):
        with self.lock:
            self._save()

    def _save(self):
        current = self._current()
        if current == self.saved:
            return
        stage, processed, total = current
        temporary = self.path.with_suffix('.tmp')
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps({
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
