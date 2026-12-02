"""macOS system counters sampled by the plot worker."""

import ctypes
from functools import lru_cache
import re
import subprocess
import sys
from time import monotonic


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=0.5)
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=1)
def hostPort():
    kernel = ctypes.CDLL(None)
    return kernel, kernel.mach_host_self()


def sampleHardware(epoch, history):
    if sys.platform != "darwin":
        return

    kernel, host = hostPort()
    ticks = (ctypes.c_uint32 * 4)()
    count = ctypes.c_uint32(4)
    result = kernel.host_statistics(host, 3, ticks, ctypes.byref(count))
    tick_values = tuple(ticks) if result == 0 else None

    gpu = command("/usr/sbin/ioreg", "-r", "-d", "1", "-c", "AGXAccelerator")
    activity = re.search(r'"Device Utilization %"\s*=\s*(\d+)', gpu)
    gpu_memory = re.search(r'"In use system memory"\s*=\s*(\d+)', gpu)
    vm = command("/usr/bin/vm_stat")
    page_size = re.search(r"page size of (\d+) bytes", vm)
    swap = dict((key, int(value)) for key, value in re.findall(r"^(Swapins|Swapouts):\s*(\d+)", vm, re.M))

    row = dict(epoch=epoch, time=monotonic(), ticks=tick_values, swap=swap,
               gpu=float(activity[1]) if activity else None,
               gpu_memory=float(gpu_memory[1])/2**30 if gpu_memory else None)
    if history:
        previous = history[-1]
        if tick_values and previous["ticks"]:
            delta = [(now - old) % 2**32 for now, old in zip(tick_values, previous["ticks"])]
            if sum(delta):
                row["cpu"] = 100*(1 - delta[2]/sum(delta))
        if page_size:
            for key, value in swap.items():
                old = previous["swap"].get(key)
                if old is not None and value >= old:
                    row[key] = (value-old)*int(page_size[1])/2**20/(row["time"]-previous["time"])
    history.append(row)
