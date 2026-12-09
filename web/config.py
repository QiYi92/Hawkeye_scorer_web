import os
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    odbc: str
    data: Path
    source_name: str
    rtsp: str
    replay: Path | None
    device: str
    preview_rtsp_targets: str = ''
    postgres: str = ''

    @property
    def connection(self):
        return self.postgres or self.odbc

    @classmethod
    def from_env(cls):
        replay = os.getenv('HAWKEYE_REPLAY_DIR', '')
        name = os.getenv('HAWKEYE_SOURCE_NAME', '降落区机位').strip()
        if not 1 <= len(name) <= 100:
            raise ValueError('请使用 1–100 个字符的机位名称')
        return cls(
            os.getenv('HAWKEYE_SQL_CONNECTION', ''),
            Path(os.getenv('HAWKEYE_DATA_DIR', str(PROJECT / 'data'))).resolve(),
            name,
            os.getenv('HAWKEYE_RTSP_URL', ''),
            Path(replay).resolve() if replay else None,
            os.getenv('HAWKEYE_DEVICE', 'auto'),
            os.getenv('HAWKEYE_PREVIEW_RTSP_TARGETS', ''),
            os.getenv('HAWKEYE_POSTGRES_URL', ''),
        )

    def run_dir(self, run_id):
        return self.data / str(run_id)
