"""Shared RTSP configuration for the Web and scoring Worker."""
from dataclasses import dataclass
from ipaddress import IPv6Address
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import urlsplit

MAX_URL = 2048
HOST = re.compile(r'[a-z0-9-]+(?:\.[a-z0-9-]+)*', re.ASCII)


class SourceUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class ScoringInput:
    rtsp: str = ''
    replay: Path | None = None


def validate_rtsp(url):
    if not url.startswith('rtsp://') or len(url) > MAX_URL or re.search(r'[^!-~]|[\\#]', url):
        raise ValueError
    parts = urlsplit(url)
    if not parts.path or parts.netloc.count('@') > 1:
        raise ValueError
    authority = parts.netloc.rsplit('@', 1)[-1]
    host = parts.hostname or ''
    port = parts.port
    if not host or port == 0:
        raise ValueError
    if authority.startswith('['):
        IPv6Address(host)
        if not re.fullmatch(r'\[[0-9a-fA-F:.]+\](?::[0-9]+)?', authority):
            raise ValueError
    elif not HOST.fullmatch(host) or not re.fullmatch(r'[a-zA-Z0-9.-]+(?::[0-9]+)?', authority):
        raise ValueError


def save_address(path, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            json.dump({'url': url}, file)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Sources:
    def __init__(self, settings):
        self.settings = settings
        self.path = settings.data / 'preview-source.json'
        self.lock = Lock()

    def rtsp_url(self):
        try:
            with self.lock:
                url = json.loads(self.path.read_text(encoding='utf-8'))['url']
            if not isinstance(url, str):
                raise ValueError
            return url
        except FileNotFoundError:
            return self.settings.rtsp
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            raise SourceUnavailable('无法读取总览保存的视频流地址，请在「视频流总览」重新保存') from None

    def save_rtsp(self, url):
        with self.lock:
            save_address(self.path, url)

    def scoring_input(self):
        if self.settings.replay is not None:
            if not self.settings.replay.is_dir():
                raise SourceUnavailable('配置的 TS 回放目录不可用')
            return ScoringInput(replay=self.settings.replay)
        url = self.rtsp_url()
        if not url:
            raise SourceUnavailable('请在「视频流总览」输入并保存 RTSP 地址后开始计分')
        try:
            validate_rtsp(url)
        except ValueError:
            raise SourceUnavailable('RTSP 地址无效，请在「视频流总览」重新保存') from None
        return ScoringInput(rtsp=url)
