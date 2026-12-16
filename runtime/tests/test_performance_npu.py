from contextlib import closing
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
from unittest import TestCase
from unittest.mock import Mock, patch

from web.performance import PerformanceMonitor
from web.performance_npu import NPUReader


class NPUReaderTest(TestCase):
    @patch('web.performance_npu.platform.system', return_value='Linux')
    def test_inaccessible_debugfs_does_not_imply_rockchip(self, system):
        source = Mock()
        source.open.side_effect = PermissionError()
        source.read_bytes.return_value = b'generic,pc\0'
        self.assertIsNone(NPUReader(source, source, source).read())

    @patch('web.performance_npu.platform.system', return_value='Linux')
    def test_keeps_zero_and_exposes_only_fresh_samples(self, system):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / 'load'
            snapshot.write_text('NPU load: Core0: 0%, Core1: 62%, Core2: 35%')
            reader = NPUReader(snapshot, root / 'debugload', root / 'compatible')
            measured = reader.read()
            self.assertEqual(measured['usage'], 62)
            self.assertEqual([core['usage'] for core in measured['cores']], [0, 62, 35])
            os.utime(snapshot, (1, 1))
            measured = reader.read()
            self.assertIsNone(measured['usage'])
            self.assertEqual([core['usage'] for core in measured['cores']], [None, None, None])

    def test_persists_npu_and_upgrades_existing_algorithm_history(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'performance.sqlite3'
            now = int(time.time())
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('''CREATE TABLE algorithm_utilization (
                    at INTEGER, run_id TEXT, stage TEXT, cpu REAL, gpu REAL, memory REAL,
                    PRIMARY KEY (at, run_id))''')
                db.execute('INSERT INTO algorithm_utilization VALUES (?, ?, ?, ?, ?, ?)',
                           (now - 10, 'old', 'pose', 1, None, 2))
            monitor = PerformanceMonitor(path)
            sample = dict(at=now, cpu=2, gpu=None, memory=3, npu=25,
                          algorithm={'run_id': 'new', 'stage': 'pose'}, **{'npu:core0': 0})
            monitor.save([sample], now)
            history = monitor.history(60, 1, now, ('npu', 'npu:core0'))
            self.assertEqual(history[0]['npu'], {'mean': 25, 'peak': 25})
            self.assertEqual(history[0]['npu:core0'], {'mean': 0, 'peak': 0})
            self.assertEqual([row['npu'] for row in monitor.algorithm_history(1, now)['rows']], [25, None])
