"""Small CPU/Gloo all-reduce stretch exercise for Lab 17.

Run from the repository root:
    .venv/Scripts/python.exe submission/s2/stretch_allreduce.py --workers 2,4 --mib 8

The reported effective bandwidth is per-rank ring-equivalent traffic,
2*(N-1)/N * tensor_bytes, divided by the measured all_reduce latency.
"""
from __future__ import annotations

import argparse
import json
import socket
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/s2/stretch_allreduce.json"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def worker(rank: int, world: int, port: int, elements: int, warmup: int,
           repeats: int, result_path: str) -> None:
    dist.init_process_group(
        backend="gloo", init_method=f"tcp://127.0.0.1:{port}",
        rank=rank, world_size=world, timeout=__import__("datetime").timedelta(seconds=120),
    )
    tensor = torch.full((elements,), float(rank + 1), dtype=torch.float32)
    expected = world * (world + 1) / 2
    for _ in range(warmup):
        dist.all_reduce(tensor)
        tensor.fill_(float(rank + 1))

    samples = []
    for _ in range(repeats):
        dist.barrier()
        start = time.perf_counter()
        dist.all_reduce(tensor)
        samples.append((time.perf_counter() - start) * 1000)
        if not torch.all(tensor == expected):
            raise RuntimeError(f"rank {rank}: all_reduce result differs from {expected}")
        tensor.fill_(float(rank + 1))
    gathered = [None for _ in range(world)] if rank == 0 else None
    dist.gather_object(samples, gathered, dst=0)
    if rank == 0:
        # The slowest rank determines collective completion latency.
        max_rank_samples = [max(values[i] for values in gathered) for i in range(repeats)]
        payload = {"workers": world, "elements": elements, "tensor_bytes": elements * 4,
                   "warmup": warmup, "repeats": repeats,
                   "p50_ms": statistics.median(max_rank_samples),
                   "p95_ms": float(torch.tensor(max_rank_samples).quantile(0.95)),
                   "rank_p50_ms": [statistics.median(v) for v in gathered],
                   "all_reduce_sum_verified": True}
        payload["ring_equivalent_bytes_per_rank"] = (
            2 * (world - 1) / world * payload["tensor_bytes"]
        )
        payload["effective_gib_s"] = (
            payload["ring_equivalent_bytes_per_rank"] / (payload["p50_ms"] / 1000) / (1024 ** 3)
        )
        Path(result_path).write_text(json.dumps(payload), encoding="utf-8")
    dist.destroy_process_group()


def run_one(world: int, elements: int, warmup: int, repeats: int) -> dict:
    port = free_port()
    with tempfile.NamedTemporaryFile(prefix="lab17-allreduce-", suffix=".json", delete=False) as f:
        result_path = Path(f.name)
    try:
        mp.spawn(worker, args=(world, port, elements, warmup, repeats, str(result_path)),
                 nprocs=world, join=True)
        return json.loads(result_path.read_text(encoding="utf-8"))
    finally:
        result_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", default="2,4", help="comma-separated Gloo world sizes")
    parser.add_argument("--mib", type=int, default=8, help="float32 tensor size in MiB")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    worlds = [int(value) for value in args.workers.split(",")]
    if any(world < 2 for world in worlds) or args.mib < 1:
        parser.error("world sizes must be >=2 and --mib must be >=1")
    if not dist.is_gloo_available():
        raise SystemExit("This PyTorch build does not include the Gloo backend")

    rows = [run_one(world, args.mib * 1024 * 1024 // 4, args.warmup, args.repeats)
            for world in worlds]
    result = {"backend": "gloo", "device": "cpu", "host": __import__("platform").platform(),
              "torch": torch.__version__, "method": "spawn", "results": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
