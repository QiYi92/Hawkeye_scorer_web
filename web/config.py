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
    postgres: str = ''
    review_device: str = ''
    profile: bool = False
    review_schp_batch: str = 'auto'
    drain_on_pose_device: bool = False
    rknn_pose_model: Path | None = None

    @property
    def connection(self):
        return self.postgres or self.odbc

    @classmethod
    def from_env(cls):
        replay = os.getenv('HAWKEYE_REPLAY_DIR', '')
        rknn_model = os.getenv('HAWKEYE_RKNN_POSE_MODEL', '').strip()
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
            os.getenv('HAWKEYE_POSTGRES_URL', ''),
            os.getenv('HAWKEYE_REVIEW_DEVICE', '').strip(),
            os.getenv('HAWKEYE_PROFILE', '') == '1',
            os.getenv('HAWKEYE_REVIEW_SCHP_BATCH', 'auto'),
            os.getenv('HAWKEYE_DRAIN_ON_POSE_DEVICE', '') == '1',
            Path(rknn_model).resolve() if rknn_model else None,
        )

    def run_dir(self, run_id):
        return self.data / str(run_id)
