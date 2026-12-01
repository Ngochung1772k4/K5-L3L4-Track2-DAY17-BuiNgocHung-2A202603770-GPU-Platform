# S2 — Predictions, measurements, and autoscaling

## Parallelism matrix

Predictions were committed before measuring (`9240a0c`, `submission/s2/predictions.yaml`, 8 workers). Speed-up is sequential wall time divided by parallel wall time.

| Workload | Predicted threads / processes / async | Measured speed-up, same order | Interpretation |
|---|---|---|---|
| W1 Python route cost | 1.0 / 5.0 / 1.0 | 0.86× / 3.32× / 1.13× | Prediction that threads would stay near sequential held. Process speed-up was below 5× because spawn/pickling costs matter for small Python tasks. |
| W2 SHA-256 checksum | 5.0 / 5.0 / 1.0 | 6.80× / 3.56× / 1.00× | Threads beat processes: the native hashing work releases the GIL, while process startup/data movement adds overhead. Async cannot overlap CPU work. |
| W3 remote-style I/O | 6.5 / 5.5 / 7.5 | 7.71× / 5.32× / 8.08× | Async was fastest and close to the 8-worker ceiling; threads also overlap waits. Processes pay extra startup and IPC costs. |

All 12 matrix cells completed. Exact seconds and the prediction-file hash/time check are in [`results/s2/matrix.json`](../../results/s2/matrix.json). The CPU is Windows 11 / Python 3.13.15 with 12 logical CPUs; these are single-run timings, so small differences are noisy.

## W1 process scaling and Amdahl fit

| Processes | Seconds | Speed-up | Efficiency |
|---:|---:|---:|---:|
| 1 | 3.763 | 1.00× | 100% |
| 2 | 1.384 | 2.72× | 136% |
| 4 | 0.897 | 4.19× | 105% |
| 8 | 0.753 | 5.00× | 62% |

A least-squares fit of `S(n)=1/(s+(1-s)/n)` to these four points gives **s ≈ 0.0708**, or about 7.1% serial work and a theoretical asymptote near 14.1×. Treat this as a rough fit, not a stable physical constant: the measured 2- and 4-process runs are superlinear, indicating warm-up/cache and one-run timing noise. At 8 processes the observed efficiency is 62%; launch, serialization, and memory contention become more visible. Source measurements: [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json).

## Spawn, executors, and sharding

`demo_spawn.py` now creates the pool only inside guarded `main()` and calls `freeze_support()`, so spawned Windows children do not recursively create pools. Process tasks are submitted as a top-level picklable function with unpacked argument columns; async tasks use a semaphore and `gather`, preserving input order while capping in-flight work. `run.py s2 spawn` returned `[0, 1, 4, 9, 16, 25, 36, 49]`.

The shard key is the full unique parcel ID, hashed with stable BLAKE2b rather than Python's process-randomized `hash()`. The run processed **6,000/6,000 exactly once**, with 0 duplicates, 0 missing and **1.02×** max-to-mean imbalance across four processes ([`results/s2/shard.json`](../../results/s2/shard.json)).

## CPU versus queue autoscaling

The exported replay uses the measured S1 model cold start of 0.1551 s and trace seed 1947. The CPU policy stayed at one worker: simulated busy CPU tops out at 15%, well below its HPA-style 60% target, although the queue grows. The queue policy estimates offered work from served work plus positive queue growth, forecasts a rising ramp across `T_cold`, counts pending workers, drains backlog toward a two-second target, and keeps a 30-second scale-down window.

| Policy | p95 wait | Worker-seconds | Late task-seconds | Simulated cost* |
|---|---:|---:|---:|---:|
| CPU | 210 s | 296 | 249,346 | 50,165.2 |
| Queue | 1 s | 615 | 0 | 615.0 |

*The replay cost is worker-seconds + 0.2 × task-seconds waiting beyond the two-second SLO; it is not a cloud-dollar bill. Both policies served the same 2,351 requests. The queue policy spends more worker time to avoid a 210-second tail. Full outputs are in [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json), and [`results/s2.json`](../../results/s2.json).

I also stress-replayed the ramp-aware policy with 10 s and 40 s cold starts. Across seeds 1000–1049, the 40 s case averaged 4,826 simulated cost units and 18.7 s p95; a simpler backlog-only policy averaged 6,564 and 24.2 s. At 10 s, the ramp-aware policy traded a small mean cost increase (759 vs 752) for lower p95 (2.06 vs 3.22 s). Per-seed results are in [`queue_cold_sweep.json`](../../results/s2/queue_cold_sweep.json). The cold-start sweep is still a simulation: a surprise peak faster than the ramp can be predicted will exceed the SLO until new GPU workers become Ready. The S3 design therefore pre-warms for the assumed dispatch window and buffers requests.
