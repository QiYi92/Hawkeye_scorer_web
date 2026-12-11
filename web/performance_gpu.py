"""Read whole-device GPU utilization without elevating the Web service."""
from collections import defaultdict
import csv
import math
from pathlib import Path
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


def numeric(value):
    try:
        result = float(value)
        return result if math.isfinite(result) and result >= 0 else None
    except (TypeError, ValueError):
        return None


def gpu_device(key, name, usage=None, used=None, total=None, *, shared=False):
    return {'id': key, 'name': name, 'usage': usage if usage is not None and valid_percent(usage) else None,
            'used_bytes': int(used) if used is not None else None, 'total_bytes': int(total) if total else None,
            'shared': shared}


def nvidia_devices(executable):
    fields = 'uuid,pci.bus_id,name,utilization.gpu,memory.used,memory.total'
    output = command_output([executable, f'--query-gpu={fields}', '--format=csv,noheader,nounits'])
    devices = []
    for row in csv.reader(output.decode('utf-8', errors='replace').splitlines(), skipinitialspace=True):
        if len(row) != 6:
            continue
        key, pci, name, usage, used, total = (value.strip() for value in row)
        used, total = numeric(used), numeric(total)
        device = gpu_device(key, name, numeric(usage), used * 2**20 if used is not None else None,
                            total * 2**20 if total is not None else None)
        # Linux sysfs uses a four-digit PCI domain; NVIDIA pads it to eight.
        device['pci'] = pci.lower()[-12:]
        devices.append(device)
    return devices


def cpu_model(system=None):
    system = system or platform.system()
    try:
        if system == 'Darwin':
            return command_output(['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
        if system == 'Windows':
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        if system == 'Linux':
            text = Path('/proc/cpuinfo').read_text(encoding='utf-8')
            match = re.search(r'^(?:model name|Hardware)\s*:\s*(.+)', text, re.MULTILINE)
            if match:
                return match[1]
            return Path('/proc/device-tree/model').read_text(encoding='utf-8').strip('\x00\n')
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def mac_devices(name):
    entries = plistlib.loads(command_output(['/usr/sbin/ioreg', '-r', '-c', 'IOAccelerator', '-a', '-d', '1']))
    devices = []
    for index, item in enumerate(entries, 1):
        stats = item.get('PerformanceStatistics', {})
        model = item.get('model')
        if isinstance(model, bytes):
            model = model.decode(errors='replace').strip('\x00')
        model = model or (name + ' GPU' if platform.machine() == 'arm64' else item.get('IOClass', 'macOS GPU'))
        shared = platform.machine() == 'arm64'
        devices.append(gpu_device(f'mac-{index}', model, numeric(stats.get('Device Utilization %')),
                                  used=numeric(stats.get('In use system memory')) if shared else None,
                                  shared=shared))
    return devices


def read_field(path):
    try:
        return path.read_text(encoding='utf-8').strip()
    except (OSError, ValueError):
        return ''


def linux_devices(exclude, drm=Path('/sys/class/drm'), names=None):
    names = names or {}
    devices = []
    for card in sorted(drm.glob('card*')):
        if not card.name.removeprefix('card').isdigit():
            continue
        device = card / 'device'
        vendor = read_field(device / 'vendor')
        if vendor not in ('0x1002', '0x10de', '0x8086'):
            continue
        identifier = device.resolve().name.lower()
        if identifier in exclude:
            continue
        maker = {'0x1002': 'AMD', '0x10de': 'NVIDIA', '0x8086': 'Intel'}[vendor]
        model = names.get(identifier) or read_field(device / 'product_name') or maker + ' ' + read_field(device / 'device')
        devices.append(gpu_device(identifier, model.strip(), numeric(read_field(device / 'gpu_busy_percent')),
                                  numeric(read_field(device / 'mem_info_vram_used')),
                                  numeric(read_field(device / 'mem_info_vram_total'))))
    return devices


def pci_names():
    executable = shutil.which('lspci')
    if not executable:
        return {}
    try:
        output = command_output([executable, '-Dmm']).decode(errors='replace')
    except (OSError, subprocess.SubprocessError):
        return {}
    return {row[0].strip(): row[2] + ' ' + row[3] for line in output.splitlines()
            if len(row := next(csv.reader([line], delimiter=' ', skipinitialspace=True))) >= 4}


def in_use_by_adapter(instances):
    totals = defaultdict(float)
    for name, value in instances:
        key = re.sub(r'^pid_\d+_', '', name.lower()).partition('#')[0]
        match = re.match(r'luid_(0x[0-9a-f]+)_(0x[0-9a-f]+)_phys_\d+_eng_', key)
        if match and valid_percent(value):
            adapter = tuple(int(item, 16) for item in match.groups())
            totals[adapter, key] += value
    values = {}
    for (adapter, _), total in totals.items():
        values[adapter] = min(100, max(values.get(adapter, 0), total))
    return values


class WindowsCounters:
    def __init__(self, path=r'\GPU Engine(*)\Utilization Percentage'):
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
        if self.pdh.PdhAddEnglishCounterW(self.query, c.c_wchar_p(path), c.c_size_t(0), c.byref(self.counter)):
            self.close()
            raise OSError('PDH GPU counter unavailable')

    def instances(self):
        if self.pdh.PdhCollectQueryData(self.query):
            return []
        c, w = self.c, self.w
        size, count = w.DWORD(), w.DWORD()
        arguments = self.counter, 0x200, c.byref(size), c.byref(count)  # PDH_FMT_DOUBLE
        self.pdh.PdhGetFormattedCounterArrayW(*arguments, None)
        if not size.value:
            return []
        buffer = c.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(*arguments, buffer):
            return []
        items = c.cast(buffer, c.POINTER(self.item))
        return [
            (items[i].name, items[i].formatted.value.number)
            for i in range(count.value)
            if items[i].name and items[i].formatted.status in (0, 1)
        ]

    def close(self):
        self.pdh.PdhCloseQuery(self.query)


class GPUReader:
    def __init__(self):
        self.system = platform.system()
        self.nvidia = shutil.which('nvidia-smi') if self.system in ('Linux', 'Windows') else None
        self.pdh = None
        self.pdh_unavailable = False
        self.model = cpu_model(self.system)
        self.linux_names = pci_names() if self.system == 'Linux' else {}
        self.windows_inventory = None
        self.windows_memory = None
        self.previous_devices = []

    def read_devices(self):
        devices = []
        if self.system == 'Darwin':
            try:
                devices = mac_devices(self.model)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        if self.nvidia:
            try:
                devices = nvidia_devices(self.nvidia)
            except (OSError, subprocess.SubprocessError):
                pass
        if self.system == 'Linux':
            known = {device['pci']: device for device in self.previous_devices if 'pci' in device}
            for fallback in linux_devices({device['pci'] for device in devices}, names=self.linux_names):
                if previous := known.get(fallback['id']):
                    fallback = dict(previous, usage=None, used_bytes=None)
                devices.append(fallback)
        if self.system == 'Windows':
            devices.extend(self.windows_devices(bool(devices)))
        if devices:
            self.previous_devices = devices
        else:
            devices = [dict(device, usage=None, used_bytes=None) for device in self.previous_devices]
        label = 'GPU 占用率由部署机驱动提供' if devices else '未检测到可读取的 GPU，请检查驱动与设备可见性'
        return devices, label

    def windows_devices(self, have_nvidia):
        if self.windows_inventory is None:
            try:
                from .windows_gpu import adapters
                self.windows_inventory = adapters()
            except (OSError, AttributeError):
                self.windows_inventory = []
        if not self.pdh_unavailable:
            try:
                if self.pdh is None:
                    self.pdh = WindowsCounters()
            except (OSError, AttributeError):
                self.pdh_unavailable = True
        if self.windows_memory is None:
            try:
                self.windows_memory = WindowsCounters(r'\GPU Adapter Memory(*)\Dedicated Usage')
            except (OSError, AttributeError):
                self.windows_memory = False
        activity = in_use_by_adapter(self.pdh.instances()) if self.pdh else {}
        memory = {}
        if self.windows_memory:
            for name, value in self.windows_memory.instances():
                match = re.search(r'luid_(0x[0-9a-f]+)_(0x[0-9a-f]+)', name.lower())
                if match and numeric(value) is not None:
                    key = tuple(int(part, 16) for part in match.groups())
                    memory[key] = memory.get(key, 0) + value
        return [gpu_device(f'windows-{key[0]:x}-{key[1]:x}', name, activity.get(key), memory.get(key), total,
                           shared=not total)
                for vendor, key, name, total in self.windows_inventory if not (have_nvidia and vendor == 0x10de)]

    def close(self):
        if self.pdh is not None:
            self.pdh.close()
        if self.windows_memory:
            self.windows_memory.close()
