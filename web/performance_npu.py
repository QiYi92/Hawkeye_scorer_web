"""Read Rockchip NPU counters directly or from a restricted runtime snapshot."""
import os
from pathlib import Path
import platform
import re
import time


SNAPSHOT = Path('/run/hawkeye-npu/load')
DEBUG_LOAD = Path('/sys/kernel/debug/rknpu/load')
COMPATIBLE = Path('/sys/firmware/devicetree/base/compatible')
CORE = re.compile(r'\bCore\s*(\d+)\s*:\s*(\d{1,3})\s*%', re.IGNORECASE)
SINGLE_LOAD = re.compile(r'^\s*NPU load:\s*(\d{1,3})\s*%\s*$', re.IGNORECASE)
ROCKCHIP_NPUS = tuple(f'rockchip,{soc}'.encode() for soc in ('rk3566', 'rk3568', 'rk3576', 'rk3588'))


def parse_load(text):
    single = SINGLE_LOAD.fullmatch(text)
    if single and (value := int(single[1])) <= 100:
        return {0: value}
    return {int(core): int(value) for core, value in CORE.findall(text) if int(value) <= 100}


class NPUReader:
    def __init__(self, snapshot=SNAPSHOT, debug_load=DEBUG_LOAD, compatible=COMPATIBLE):
        self.snapshot = snapshot
        self.debug_load = debug_load
        self.detected = False
        self.core_ids = ()
        self.enabled = platform.system() == 'Linux'
        if self.enabled:
            try:
                identifiers = compatible.read_bytes().split(b'\0')
            except OSError:
                identifiers = ()
            self.detected = any(name.startswith(ROCKCHIP_NPUS) for name in identifiers)

    def read(self):
        if not self.enabled:
            return None
        cores = {}
        try:
            with self.snapshot.open(encoding='ascii', errors='replace') as stream:
                # Check freshness on the same inode as the contents across atomic replacements.
                age = time.time() - os.fstat(stream.fileno()).st_mtime
                if 0 <= age <= 5:
                    cores = parse_load(stream.read(4096))
                self.detected = True
        except OSError:
            pass
        if not cores:
            try:
                with self.debug_load.open(encoding='ascii', errors='replace') as stream:
                    self.detected = True
                    cores = parse_load(stream.read(4096))
            except OSError:
                pass
        if not self.detected:
            return None
        if cores:
            self.core_ids = tuple(sorted(cores))
        return {
            'name': 'Rockchip NPU',
            'usage': max(cores.values(), default=None),
            'cores': [{'id': f'core{index}', 'name': f'Core {index}', 'usage': cores.get(index)}
                      for index in self.core_ids],
        }
