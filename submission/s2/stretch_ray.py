"""Ray-local version of Lab 17's deterministic parcel-sharding exercise.

Run in an environment that has Ray installed:
    python submission/s2/stretch_ray.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lab.s2.distdata import parcels
from lab.s2.workloads import w2_checksum
from lab.s2.shard import shard_key, shard_of


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    import ray

    @ray.remote
    def process_shard(rank: int, n: int, all_ids: list[str]) -> tuple[int, list[str], float]:
        start = time.perf_counter()
        mine = [parcel for parcel in all_ids
                if shard_of(shard_key(parcel), n) == rank]
        for parcel in mine:
            w2_checksum(len(parcel), blocks=1)
        return rank, mine, time.perf_counter() - start

    ids = parcels()
    ray.init(num_cpus=args.workers, include_dashboard=False, log_to_driver=False,
             ignore_reinit_error=True)
    try:
        ids_ref = ray.put(ids)
        t0 = time.perf_counter()
        outputs = ray.get([process_shard.remote(rank, args.workers, ids_ref)
                           for rank in range(args.workers)])
        wall = time.perf_counter() - t0
    finally:
        ray.shutdown()

    seen: dict[str, int] = {}
    for _, mine, _ in outputs:
        for parcel in mine:
            seen[parcel] = seen.get(parcel, 0) + 1
    counts = {rank: len(mine) for rank, mine, _ in outputs}
    worker_s = {rank: elapsed for rank, _, elapsed in outputs}
    result = {
        "framework": "ray-local", "ray_version": ray.__version__, "workers": args.workers,
        "total": len(ids), "processed_once": sum(v == 1 for v in seen.values()),
        "duplicates": sum(v > 1 for v in seen.values()), "missing": len(ids) - len(seen),
        "per_worker": counts, "per_worker_s": worker_s, "wall_s": wall,
        "worker_time_p50_s": statistics.median(worker_s.values()),
        "imbalance": max(counts.values()) / max(1, len(ids) / args.workers),
        "process_reference_wall_s": json.loads(
            (ROOT / "results/s2/shard.json").read_text(encoding="utf-8")
        )["wall_s"],
    }
    result["ray_vs_process_wall_ratio"] = wall / result["process_reference_wall_s"]
    out = ROOT / "results/s2/stretch_ray.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
