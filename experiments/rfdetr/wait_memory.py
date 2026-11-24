"""Wait until a job of a given size can start without starving the machine, then exit 0 (or 1 after the time limit).

    python experiments/rfdetr/wait_memory.py --commit-gb 13 --gpu-gb 9 [--floor-gb 8] [--hours 6]

The machine is shared. Its commit charge (RAM + page file) is what runs out first: a process that cannot commit dies
with "the paging file is too small" (os error 1455), and it may be somebody else's. So a job that will commit
``--commit-gb`` starts only while that still leaves ``--floor-gb`` free, and only while the GPU has ``--gpu-gb`` free.
Checked every 30 s; three good readings in a row are required, so that a job between two phases is not mistaken for
free memory. Used as the first step of a background command chain: the chain waits, nobody polls it.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time


def free_commit_gb() -> float:
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"],
                         capture_output=True, text=True).stdout.strip()
    return float(out) / 1024 / 1024


def free_gpu_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(",")
    return (float(out[0]) - float(out[1])) / 1024


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit-gb", type=float, required=True)
    parser.add_argument("--gpu-gb", type=float, default=0.0)
    parser.add_argument("--floor-gb", type=float, default=8.0)
    parser.add_argument("--hours", type=float, default=6.0)
    args = parser.parse_args()
    started, good = time.time(), 0
    while True:
        commit, gpu = free_commit_gb(), free_gpu_gb()
        fine = commit >= args.commit_gb + args.floor_gb and gpu >= args.gpu_gb
        good = good + 1 if fine else 0
        print(f"{time.strftime('%H:%M:%S')} free commit {commit:.1f} GB, free GPU {gpu:.1f} GB -> {'ok' if fine else 'wait'}", flush=True)
        if good >= 3:
            sys.exit(0)
        if time.time() - started > args.hours * 3600:
            print("gave up waiting", flush=True)
            sys.exit(1)
        time.sleep(30)
