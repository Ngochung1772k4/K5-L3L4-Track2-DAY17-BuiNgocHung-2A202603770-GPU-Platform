# S1 — Optimisation notes

## Profile diagnosis

The baseline profile measured 5.90 ms median data wait and 21.12 ms moving tensors plus compute per training step. The GPU compute path dominated, and host synchronization plus sending already-expanded float frames over PCIe left avoidable overhead. I changed one factor per tagged run and used the frozen FP32 prediction-agreement guard (minimum 0.98).

## Measurements

| Tag | Train img/s | Epoch s | Inference img/s | Infer batch | p50 / p95 batch ms | Agreement | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 789 | 12.67 | 1,948 | 16 | 3.84 / 6.28 | 1.0000 | reference |
| amp | 708 | 14.13 | 1,831 | 16 | 4.08 / 7.18 | 0.9995 | valid, slower |
| no_item_sync | 1,029 | 9.72 | 2,028 | 16 | 3.24 / 6.00 | 1.0000 | best training before later path work |
| pinned_io (final) | 1,064 | 9.40 | 8,079 | 64 | 6.63 / 6.78 | 0.9960 | exported; 4.15× baseline inference |
| channels_last | 1,059 | 9.44 | 2,253 | 16 | 2.86 / 4.39 | 1.0000 | cold 8.12 s |
| channels_last_b64 | 990 | 10.10 | 2,225 | 64 | 9.88 / 37.55 | 0.9995 | rejected; slow tail |
| uint8_transfer | 955 | 10.47 | 3,068 | 16 | 3.14 / 4.51 | 0.9995 | GPU normalization |
| uint8_gpu_resize | 1,004 | 9.96 | 4,154 | 16 | 3.01 / 5.62 | 0.9965 | GPU resize, valid |
| uint8_gpu_resize_b32 | 1,081 | 9.25 | 6,666 | 32 | 3.90 / 4.90 | 0.9985 | valid |
| uint8_gpu_resize_b64 | 1,034 | 9.67 | 7,968 | 64 | 6.66 / 6.82 | 0.9935 | valid |
| workers4 | 345 | 28.99 | 92 | 16 | 3.44 / 34.23 | 1.0000 | rejected; Windows spawn overhead |
| infer32 | 1,023 | 9.77 | 2,150 | 16 | 3.22 / 4.43 | 0.3545 | rejected; agreement guard failed |

Raw data for every tag is retained under `results/s1/bench_*.json`. `pinned_io` was re-run after the final code changes, and `results/s1.json` points to that run. All eligible tags retain at least 0.98 agreement; `infer32` is excluded.

## What changed

1. **AMP was not selected.** It reduced training throughput 10.3% and inference throughput 6.0% against baseline; p95 rose from 6.28 to 7.18 ms. Agreement remained 0.9995, so it was valid but slower.
2. **Remove per-step `.item()` synchronization.** Loss tensors stay detached on the GPU during training; logging synchronizes only at the existing 100-step interval, and the full loss list copies to CPU once at epoch end. Training rose from 789 to 1,029 img/s (**+30.4%**).
3. **Pin memory and use non-blocking copies.** CUDA DataLoaders pin their batches and training transfers use `non_blocking=True`; the frozen inference loop already uses non-blocking transfer. This is the `pinned_io` stage and preserves the model and prediction guard.
4. **Keep inference input compact until it reaches the GPU.** The CIFAR-derived source is 32×32 uint8. The inference loader now transfers those bytes rather than CPU-resized, normalized float tensors. On GPU, bilinear resize to 64×64, byte rounding, and normalization reproduce the frozen preprocessing closely: agreement was 0.9995 after GPU normalization alone and 0.9965 after moving resize too. Throughput climbed from 2,065 img/s in the original pinned-I/O run to 4,154 img/s at batch 16.
5. **Increase inference batch size.** Batch 32 reached 6,666 img/s at 0.9985 agreement. Batch 64 reached 7,968 img/s at 0.9935 agreement. The final `pinned_io` rerun measured 8,079 img/s and 0.9960 agreement. Its p95 is per 64-image batch; it is higher than the old batch-16 p95, while throughput is 4.15× baseline and cold start is 0.155 s. For the S3 plan, one API request is one 64-crop manifest, matching this batch size.
6. **Rejected alternatives:** cuDNN channels-last/autotuning reached 2,253 img/s but took 8.12 s on first use; four DataLoader workers fell to 92 img/s due Windows spawn overhead; downsampling the model input to 32×32 failed agreement at 0.3545. The prior channels-last/batch64 configuration had p95 37.55 ms and did not improve throughput.

The final inference speed-up exceeds the repo's provisional 2× RTX 3050 floor. That floor remains marked uncalibrated; the result is a measured local GPU benchmark, not a cloud service SLA.
