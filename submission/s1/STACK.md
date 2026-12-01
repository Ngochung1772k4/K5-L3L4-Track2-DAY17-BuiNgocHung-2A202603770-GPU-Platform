# S1 — Stack and baseline

## Environment

- Windows 11, Python 3.13.15, 12 logical CPUs (AMD64), multiprocessing start method `spawn`.
- NVIDIA GeForce RTX 3050 Laptop GPU, 4 GiB, driver 566.07, CUDA 12.6, PyTorch 2.14.1+cu126, cuDNN 9.10.2; CUDA is available.
- Model: ResNet-18 with 10 output classes. Training uses batches of 16. Inference uses batches of 64; compact 32×32 uint8 source frames are resized, rounded to byte values, and normalized on the GPU.
- Evidence: [`results/env.json`](../../results/env.json), [`results/local.json`](../../results/local.json), and the fingerprints in each `results/s1/bench_*.json`.

## Baseline

The frozen benchmark reports one training epoch at **789 img/s (12.67 s)** and inference at **1,948 img/s**, with **p50 3.84 ms / p95 6.28 ms** per batch, **0.196 s** cold start, and prediction agreement **1.000** against the frozen FP32 reference. The run is marked valid on CUDA.

The profile summary measured a median **5.90 ms waiting for data** and **21.12 ms moving tensors plus computing** per step. The GPU side dominated elapsed time, while CPU-side synchronization and transfer overhead were still avoidable. See [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json) and [`results/s1/trace_baseline.json`](../../results/s1/trace_baseline.json).

## Best exported run

The requested `pinned_io` tag is exported in [`results/s1.json`](../../results/s1.json): **8,078.64 img/s**, batch 64, p50 **6.63 ms**, p95 **6.78 ms**, cold start **0.1551 s**, agreement **0.996**, valid CUDA device. This is **4.15×** baseline throughput while staying above the 0.98 agreement guard. Latency is measured per batch, and the final batch is four times larger than baseline. The selected raw run is [`results/s1/bench_pinned_io.json`](../../results/s1/bench_pinned_io.json).
