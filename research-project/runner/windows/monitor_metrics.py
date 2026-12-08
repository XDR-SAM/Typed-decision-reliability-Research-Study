"""Read local Windows and NVIDIA counters without importing the ML environment."""

from collections import deque
import ctypes
from ctypes import wintypes
import shutil
import subprocess
import time


class MemoryStatus(ctypes.Structure):
    _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
        (name, ctypes.c_uint64) for name in (
            'physical_total', 'physical_available', 'page_total', 'page_available',
            'virtual_total', 'virtual_available', 'virtual_extended_available',
        )
    ]


class DesktopMetrics:
    def __init__(self):
        kernel = ctypes.windll.kernel32
        self.system_times = kernel.GetSystemTimes
        self.system_times.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 3
        self.system_times.restype = wintypes.BOOL
        self.memory_status = kernel.GlobalMemoryStatusEx
        self.memory_status.argtypes = [ctypes.POINTER(MemoryStatus)]
        self.memory_status.restype = wintypes.BOOL
        self.previous = None
        self.nvidia_smi = shutil.which('nvidia-smi')

    def sample(self):
        idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
        cpu = None
        if self.system_times(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            current = (idle.value, kernel.value + user.value)
            if self.previous:
                idle_delta, total_delta = (x-y for x, y in zip(current, self.previous))
                if total_delta > 0:
                    cpu = round(100 * max(0, min(1, 1-idle_delta/total_delta)))
            self.previous = current
        memory = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        ram = None
        if self.memory_status(ctypes.byref(memory)):
            ram = (memory.physical_total-memory.physical_available, memory.physical_total)
        return {'cpu': cpu, 'ram': ram, 'gpu': self.sample_gpu()}

    def sample_gpu(self):
        if not self.nvidia_smi:
            return None
        try:
            result = subprocess.run([
                self.nvidia_smi, '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu',
                '--format=csv,noheader,nounits',
            ], capture_output=True, text=True, check=True, timeout=3, creationflags=subprocess.CREATE_NO_WINDOW)
            name, usage, used, total, temperature = (item.strip() for item in result.stdout.splitlines()[0].split(','))
            return {'name': name, 'usage': int(usage), 'used_mib': int(used), 'total_mib': int(total),
                    'temperature': float(temperature)}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None


class TransferRate:
    def __init__(self):
        self.samples = deque(maxlen=6)

    def update(self, amount, now=None):
        now = time.monotonic() if now is None else now
        if self.samples and amount < self.samples[-1][1]:
            self.samples.clear()
        self.samples.append((now, amount))
        while len(self.samples) > 2 and now-self.samples[0][0] > 6:
            self.samples.popleft()
        start, earlier = self.samples[0]
        elapsed = now-start
        return (amount-earlier)/elapsed if elapsed >= 1 else None
