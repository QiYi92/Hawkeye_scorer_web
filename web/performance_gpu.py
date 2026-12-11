"""Read whole-device GPU utilization without elevating the Web service."""
from collections import defaultdict
import math
import platform
import plistlib
import re
import shutil
import subprocess


def command_output(args):
    result = subprocess.run(args, capture_output=True, timeout=.7, check=True)
    return result.stdout


def valid_percent(value):
    return math.isfinite(value) and 0 <= value <= 100


def mac_utilization():
    entries = plistlib.loads(command_output(['/usr/sbin/ioreg', '-r', '-c', 'IOAccelerator', '-a', '-d', '1']))
    values = [item.get('PerformanceStatistics', {}).get('Device Utilization %') for item in entries]
    return max((value for value in values if isinstance(value, (int, float)) and valid_percent(value)), default=None)


def nvidia_utilization(executable):
    output = command_output([executable, '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'])
    values = []
    for line in output.decode('utf-8', errors='replace').splitlines():
        try:
            value = float(line.strip())
        except ValueError:
            continue
        if valid_percent(value):
            values.append(value)
    return max(values, default=None)


def busiest_engine(instances):
    totals = defaultdict(float)
    for name, value in instances:
        # The PID prefix identifies a process using an engine, not a separate engine.
        key = re.sub(r'^pid_\d+_', '', name.lower()).partition('#')[0]
        if key.startswith('luid_') and '_phys_' in key and '_eng_' in key and valid_percent(value):
            totals[key] += value
    return min(100, max(totals.values())) if totals else None


class WindowsCounters:
    def __init__(self):
        import ctypes as c
        from ctypes import wintypes as w

        class CounterValue(c.Union):
            _fields_ = [('number', c.c_double), ('large', c.c_longlong), ('string', w.LPWSTR)]

        class Formatted(c.Structure):
            _fields_ = [('status', w.DWORD), ('value', CounterValue)]

        class Item(c.Structure):
            _fields_ = [('name', w.LPWSTR), ('formatted', Formatted)]

        self.c, self.w, self.item = c, w, Item
        self.pdh = c.WinDLL('pdh')
        self.query, self.counter = w.HANDLE(), w.HANDLE()
        if self.pdh.PdhOpenQueryW(None, c.c_size_t(0), c.byref(self.query)):
            raise OSError('PDH query unavailable')
        path = r'\GPU Engine(*)\Utilization Percentage'
        if self.pdh.PdhAddEnglishCounterW(self.query, c.c_wchar_p(path), c.c_size_t(0), c.byref(self.counter)):
            self.close()
            raise OSError('PDH GPU counter unavailable')

    def read(self):
        if self.pdh.PdhCollectQueryData(self.query):
            return None
        c, w = self.c, self.w
        size, count = w.DWORD(), w.DWORD()
        arguments = self.counter, 0x200, c.byref(size), c.byref(count)  # PDH_FMT_DOUBLE
        self.pdh.PdhGetFormattedCounterArrayW(*arguments, None)
        if not size.value:
            return None
        buffer = c.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(*arguments, buffer):
            return None
        items = c.cast(buffer, c.POINTER(self.item))
        return busiest_engine(
            (items[i].name, items[i].formatted.value.number)
            for i in range(count.value)
            if items[i].name and items[i].formatted.status in (0, 1)
        )

    def close(self):
        self.pdh.PdhCloseQuery(self.query)


class GPUReader:
    def __init__(self):
        self.system = platform.system()
        self.nvidia = shutil.which('nvidia-smi') if self.system == 'Windows' else None
        self.pdh = None
        self.pdh_unavailable = False

    def read(self):
        if self.system == 'Darwin':
            try:
                value = mac_utilization()
                if value is not None:
                    return value, 'macOS GPU'
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            return None, 'macOS 未提供可读取的 GPU 占用率'
        if self.system == 'Windows':
            if self.nvidia:
                try:
                    value = nvidia_utilization(self.nvidia)
                    if value is not None:
                        return value, 'NVIDIA GPU · 多卡取最高'
                except (OSError, subprocess.SubprocessError):
                    pass
            if not self.pdh_unavailable:
                try:
                    if self.pdh is None:
                        self.pdh = WindowsCounters()
                    value = self.pdh.read()
                    if value is not None:
                        return value, 'Windows GPU · 最忙引擎'
                except (OSError, AttributeError):
                    self.pdh_unavailable = True
            return None, 'Windows GPU 暂无可读取的计数器数据'
        return None, '当前平台未提供 GPU 采集器'

    def close(self):
        if self.pdh is not None:
            self.pdh.close()
