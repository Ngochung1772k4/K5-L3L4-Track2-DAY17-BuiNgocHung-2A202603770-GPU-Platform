# S1 — Stack and baseline

## Environment

- Windows 11, Python 3.13.15, 12 logical CPUs (AMD64), multiprocessing start method `spawn`.
- NVIDIA GeForce RTX 3050 Laptop GPU, 4 GiB, driver 566.07, CUDA 12.6, PyTorch 2.14.1+cu126, cuDNN 9.10.2; CUDA is available.
- Model: ResNet-18 with 10 output classes. The pipeline resizes CIFAR-10-derived parcel-sized images to 64×64 and trains/infer batches of 16.
- Evidence: [`results/env.json`](../../results/env.json), [`results/local.json`](../../results/local.json), and the fingerprints in each `results/s1/bench_*.json`.

## Baseline

The frozen benchmark reports one training epoch at **789 img/s (12.67 s)** and inference at **1,948 img/s**, with **p50 3.84 ms / p95 6.28 ms** per batch, **0.196 s** cold start, and prediction agreement **1.000** against the frozen FP32 reference. The run is marked valid on CUDA.

The profile summary measured a median **5.90 ms waiting for data** and **21.12 ms moving tensors plus computing** per step. The GPU side dominated elapsed time, while CPU-side synchronization and transfer overhead were still avoidable. See [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json) and [`results/s1/trace_baseline.json`](../../results/s1/trace_baseline.json).

## Best exported run

The requested `pinned_io` tag is exported in [`results/s1.json`](../../results/s1.json): **2,065.30 img/s**, batch 16, p50 **3.21 ms**, p95 **4.76 ms**, cold start **0.1859 s**, agreement **1.000**, valid CUDA device. A later channels-last experiment reached 2,253 img/s but took 8.1 s cold; its raw run is retained for comparison, while the export stays on `pinned_io`. The selected raw run is [`results/s1/bench_pinned_io.json`](../../results/s1/bench_pinned_io.json).
