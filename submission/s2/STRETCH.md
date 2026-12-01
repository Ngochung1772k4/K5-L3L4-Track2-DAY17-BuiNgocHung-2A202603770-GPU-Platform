# S2 optional stretch measurements

## CPU/Gloo all-reduce

`stretch_allreduce.py` uses spawned Gloo ranks on the Windows laptop. Each rank all-reduces an 8 MiB float32 tensor; all ranks verify the expected sum. The reported effective bandwidth is ring-equivalent traffic `2(N−1)/N × S` divided by collective p50 latency. Reproduce with `.venv/Scripts/python.exe submission/s2/stretch_allreduce.py --workers 2,4 --mib 8 --repeats 20`.

| Ranks | Tensor | p50 | p95 | Ring-equivalent bytes/rank | Effective bandwidth |
|---:|---:|---:|---:|---:|---:|
| 2 | 8 MiB | 25.76 ms | 54.70 ms | 8 MiB | 0.303 GiB/s |
| 4 | 8 MiB | 15.53 ms | 48.20 ms | 12 MiB | 0.755 GiB/s |

This is local process communication on one laptop, not a network-cluster result; tail latency is noisy. Windows emitted a c10d socket warning for a container hostname, but both world sizes completed and verified the reduction. Raw data: [`stretch_allreduce.json`](../../results/s2/stretch_allreduce.json).

## Ray local shard

The Ray version put the 6,000-ID input in the local object store and dispatched one task per shard. It processed every parcel once with no duplicates or missing IDs and 1.017× imbalance. Wall time was 1.879 s versus 1.889 s for the multiprocessing reference in `shard.json`, effectively tied at this workload size. Ray makes remote task submission and object references explicit, at the cost of installing and starting a local Ray runtime; it did not improve this small local workload. The run used Ray 2.60.1 on Windows, whose [official documentation labels Windows support beta](https://docs.ray.io/en/latest/ray-overview/installation.html). Reproduce in an isolated environment with `uv venv "$env:TEMP\lab17-ray-env" --python 3.13`, `uv pip install --python "$env:TEMP\lab17-ray-env\Scripts\python.exe" ray==2.60.1`, then `& "$env:TEMP\lab17-ray-env\Scripts\python.exe" submission/s2/stretch_ray.py --workers 4`. Raw data: [`stretch_ray.json`](../../results/s2/stretch_ray.json).

## Free-threaded CPython

`stretch_free_threaded.py` runs the same 16 W1 route-cost tasks (800,000 Python iterations per task), interleaves configurations, takes three measurements per configuration, and checks all outputs against sequential results. Install the interpreter with `uv python install 3.14t`; then run `.venv/Scripts/python.exe submission/s2/stretch_free_threaded.py --repeats 3 --out results/s2/stretch_threads_313.json` for the standard interpreter and `uv run --no-project --python 3.14t submission/s2/stretch_free_threaded.py --repeats 3 --out results/s2/stretch_threads_314t.json` for the free-threaded build.

| Interpreter | GIL | Sequential p50 | Threads 1 | Threads 2 | Threads 4 | Threads 8 |
|---|---:|---:|---:|---:|---:|---:|
| CPython 3.13.15 | enabled | 3.007 s | 1.03× | 1.01× | 1.00× | 0.97× |
| CPython 3.14.5 free-threaded | disabled | 3.340 s | 1.00× | 2.69× | 4.03× | 6.33× |

On this run, standard CPython stays flat because W1 is pure Python and holds the GIL. The free-threaded build parallelizes W1 across cores; its sequential time is a little slower, but eight threads produce the largest throughput. Every mode returned the same values. These are laptop-local results, not portable speed guarantees. Full timings: [`stretch_threads_313.json`](../../results/s2/stretch_threads_313.json) and [`stretch_threads_314t.json`](../../results/s2/stretch_threads_314t.json).
