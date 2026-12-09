"""Bounded snapshots of operator-safe Demo16 events."""
from collections import deque
from datetime import datetime, timezone
import json
import logging

MAX_ENTRIES = 500
MAX_MESSAGE = 512
MAX_SNAPSHOT = 2 * 1024 * 1024


def snapshot_path(data, run_id):
    return data / '.terminal' / f'{run_id}.json'


class RunTerminal(logging.Handler):
    def __init__(self, path):
        super().__init__(logging.INFO)
        self.path = path
        self.entries = deque(maxlen=MAX_ENTRIES)
        self.sequence = 0
        self.published = 0

    def emit(self, record):
        # Only reviewed call sites opt in. Never persist arbitrary subprocess output,
        # exception tracebacks, connection strings, or formatted filesystem paths.
        message = getattr(record, 'terminal_message', None)
        if message is True:
            try:
                message = record.getMessage()
            except (TypeError, ValueError):
                return
        if isinstance(message, str):
            self.add(message, record.levelname)

    def add(self, message, level='INFO'):
        with self.lock:
            self.sequence += 1
            self.entries.append({
                'sequence': self.sequence,
                'time': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'level': level,
                'message': ' '.join(message.split())[:MAX_MESSAGE],
            })

    def publish(self):
        with self.lock:
            if self.published == self.sequence:
                return
            snapshot = list(self.entries)
            sequence = self.sequence
        temporary = self.path.with_suffix('.tmp')
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open('w', encoding='utf-8') as output:
                json.dump(snapshot, output, ensure_ascii=False, separators=(',', ':'))
            temporary.replace(self.path)
            self.published = sequence
        except OSError:
            # The local terminal and scoring must keep running if this view cannot publish.
            return
        finally:
            remove_file(temporary)


def remove_file(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def read_entries(path, after):
    try:
        with path.open('rb') as snapshot:
            raw = snapshot.read(MAX_SNAPSHOT + 1)
        if len(raw) > MAX_SNAPSHOT:
            return [], False
        entries = json.loads(raw)
        if not isinstance(entries, list) or not entries or len(entries) > MAX_ENTRIES:
            return [], False
        first, last = entries[0]['sequence'], entries[-1]['sequence']
        reset = after < first - 1 or after > last
        return (entries if reset else [entry for entry in entries if entry['sequence'] > after]), reset
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return [], False
