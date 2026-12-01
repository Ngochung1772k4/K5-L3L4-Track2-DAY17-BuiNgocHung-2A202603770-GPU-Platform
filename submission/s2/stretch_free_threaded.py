"""Compare the W1 Python workload with standard and free-threaded CPython.

Run with two interpreters, e.g.:
  .venv/Scripts/python.exe submission/s2/stretch_free_threaded.py --out results/s2/stretch_threads_313.json
  uv run --no-project --python 3.14t submission/s2/stretch_free_threaded.py --out results/s2/stretch_threads_314t.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lab.s2.workloads import w1_route_cost

def timed(mode: str, workers: int, tasks: list[tuple[int]], steps: int) -> tuple[float, list[int]]:
    start = time.perf_counter()
    if mode == "sequential":
        values = [w1_route_cost(seed, steps) for (seed,) in tasks]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            values = list(pool.map(lambda task: w1_route_cost(task[0], steps), tasks))
    return time.perf_counter() - start, values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", default="1,2,4,8")
    parser.add_argument("--tasks", type=int, default=16)
    parser.add_argument("--steps", type=int, default=800_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = [(seed,) for seed in range(1, args.tasks + 1)]
    reference = [w1_route_cost(seed, args.steps) for (seed,) in tasks]
    # Interleave configurations so laptop turbo/thermal drift is less likely to
    # bias every sequential run before every threaded run.
    thread_counts = [int(x) for x in args.workers.split(",")]
    timings = {("sequential", 1): []}
    for workers in thread_counts:
        timings[("threads", workers)] = []
    for _ in range(args.repeats):
        timings[("sequential", 1)].append(timed("sequential", 1, tasks, args.steps)[0])
        for workers in thread_counts:
            elapsed, values = timed("threads", workers, tasks, args.steps)
            timings[("threads", workers)].append(elapsed)
            if values != reference:
                raise RuntimeError(f"threaded result mismatch with {workers} workers")
    seq_runs = timings[("sequential", 1)]
    seq_p50 = statistics.median(seq_runs)
    results = [{"mode": "sequential", "workers": 1, "p50_s": seq_p50,
                "runs_s": seq_runs, "speedup": 1.0, "results_match": True}]
    for workers in thread_counts:
        runs = timings[("threads", workers)]
        p50 = statistics.median(runs)
        results.append({"mode": "threads", "workers": workers, "p50_s": p50,
                        "runs_s": runs, "speedup": seq_p50 / p50, "results_match": True})

    gil_fn = getattr(sys, "_is_gil_enabled", None)
    report = {"python": sys.version, "implementation": sys.implementation.name,
              "gil_enabled": gil_fn() if gil_fn else None,
              "cpu_count": __import__("os").cpu_count(), "tasks": args.tasks,
              "steps_per_task": args.steps, "repeats": args.repeats, "results": results}
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
