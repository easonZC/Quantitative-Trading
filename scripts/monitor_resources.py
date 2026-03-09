from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

import psutil


def _safe_processes(root: psutil.Process) -> list[psutil.Process]:
    try:
        children = root.children(recursive=True)
    except Exception:
        children = []
    processes: list[psutil.Process] = []
    for item in [root, *children]:
        try:
            if item.is_running() and item.status() != psutil.STATUS_ZOMBIE:
                processes.append(item)
        except Exception:
            continue
    return processes


def main() -> None:
    pid = int(sys.argv[1])
    out_path = Path(sys.argv[2])
    interval = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    proc = psutil.Process(pid)
    fieldnames = [
        "ts",
        "proc_alive",
        "proc_cpu_pct",
        "proc_rss_mb",
        "proc_vms_mb",
        "tree_cpu_pct",
        "tree_rss_mb",
        "tree_vms_mb",
        "children",
        "sys_cpu_pct",
        "sys_ram_pct",
        "gpu_util_pct",
        "gpu_mem_util_pct",
        "gpu_mem_used_mb",
        "gpu_mem_total_mb",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        psutil.cpu_percent(interval=None)
        for tracked_proc in _safe_processes(proc):
            try:
                tracked_proc.cpu_percent(interval=None)
            except Exception:
                pass

        while True:
            alive = proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
            row = {"ts": time.time(), "proc_alive": int(alive)}
            if alive:
                try:
                    processes = _safe_processes(proc)
                    row["children"] = max(0, len(processes) - 1)
                    row["tree_cpu_pct"] = 0.0
                    row["tree_rss_mb"] = 0.0
                    row["tree_vms_mb"] = 0.0
                    for tracked_proc in processes:
                        try:
                            row["tree_cpu_pct"] += tracked_proc.cpu_percent(interval=None)
                            mem = tracked_proc.memory_info()
                            row["tree_rss_mb"] += mem.rss / (1024 * 1024)
                            row["tree_vms_mb"] += mem.vms / (1024 * 1024)
                        except Exception:
                            continue

                    row["proc_cpu_pct"] = proc.cpu_percent(interval=None)
                    proc_mem = proc.memory_info()
                    row["proc_rss_mb"] = proc_mem.rss / (1024 * 1024)
                    row["proc_vms_mb"] = proc_mem.vms / (1024 * 1024)
                except Exception:
                    row["proc_cpu_pct"] = row["proc_rss_mb"] = row["proc_vms_mb"] = None
                    row["tree_cpu_pct"] = row["tree_rss_mb"] = row["tree_vms_mb"] = row["children"] = None
            else:
                row["proc_cpu_pct"] = row["proc_rss_mb"] = row["proc_vms_mb"] = None
                row["tree_cpu_pct"] = row["tree_rss_mb"] = row["tree_vms_mb"] = row["children"] = None

            row["sys_cpu_pct"] = psutil.cpu_percent(interval=None)
            row["sys_ram_pct"] = psutil.virtual_memory().percent
            try:
                query = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip().splitlines()[0]
                gpu_util, gpu_mem_util, gpu_mem_used, gpu_mem_total = [float(x.strip()) for x in query.split(",")[:4]]
            except Exception:
                gpu_util = gpu_mem_util = gpu_mem_used = gpu_mem_total = None
            row["gpu_util_pct"] = gpu_util
            row["gpu_mem_util_pct"] = gpu_mem_util
            row["gpu_mem_used_mb"] = gpu_mem_used
            row["gpu_mem_total_mb"] = gpu_mem_total
            writer.writerow(row)
            fp.flush()
            if not alive:
                break
            time.sleep(interval)


if __name__ == "__main__":
    main()
