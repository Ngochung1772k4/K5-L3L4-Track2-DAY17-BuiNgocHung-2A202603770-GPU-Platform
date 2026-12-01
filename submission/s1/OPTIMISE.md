# S1 — Optimisation notes

## What the profile said

The baseline profile measured 5.90 ms waiting for a batch and 21.12 ms for transfer plus compute. I changed one factor per tagged run and kept the frozen benchmark and FP32 agreement guard unchanged.

## Measurements

| Tag | Training img/s | Epoch s | Inference img/s | p50 / p95 batch ms | Agreement | Result |
|---|---:|---:|---:|---:|---:|---|
| baseline | 789 | 12.67 | 1,948 | 3.84 / 6.28 | 1.0000 | reference |
| amp | 708 | 14.13 | 1,831 | 4.08 / 7.18 | 0.9995 | valid, slower |
| no_item_sync | 1,029 | 9.72 | 2,028 | 3.24 / 6.00 | 1.0000 | best training rate |
| pinned_io | 1,012 | 9.88 | 2,065 | 3.21 / 4.76 | 1.0000 | exported |
| channels_last | 1,059 | 9.44 | 2,253 | 2.86 / 4.39 | 1.0000 | fastest steady-state candidate; cold 8.1 s |
| channels_last_b64 | 990 | 10.10 | 2,225 | 9.88 / 37.55 | 1.0000 | batch 64 hurt tail latency; cold 7.3 s |
| workers4 | 345 | 29.00 | 92 | 3.44 / 34.23 | 1.0000 | rejected; Windows spawn overhead dominated |
| infer32 | 1,023 | 9.78 | 2,150 | 3.22 / 4.43 | 0.3545 | rejected; failed agreement guard |

The raw measurements are in `results/s1/bench_*.json`. AMP, `no_item_sync`, `pinned_io`, `channels_last`, `channels_last_b64`, and `workers4` kept agreement above 0.98. `infer32` did not, so it is excluded from the eligible-run speed-up calculation.

## Changes and trade-offs

1. **AMP was tested and rejected as the selected configuration.** It reduced training throughput by 10.3% versus baseline and inference throughput by 6.0%; p95 rose from 6.28 to 7.18 ms. Agreement was still 0.9995, so this is a measured non-winning experiment rather than a correctness failure.
2. **Remove per-step GPU synchronization from loss collection.** `loss.item()` forced the host to wait on the GPU each step. The loop now retains detached loss tensors, logs a 100-step mean only at the existing reporting points, then copies the stacked losses to CPU once at epoch end. Training rose from 789 to 1,029 img/s (**+30.4%**); inference rose 4.1% and p95 improved 4.5%.
3. **Pinned host memory and non-blocking copies.** CUDA DataLoaders pin batches and host-to-device copies use `non_blocking=True`. Against `no_item_sync`, training was 1.7% lower (1,012 vs 1,029 img/s), but inference rose 1.8% and p95 fell 20.7% (6.00 to 4.76 ms). Against baseline, inference is **+6.0%** and p95 **−24.2%**. `pinned_io` is the requested export and provides a much shorter cold path than the later channels-last candidate.
4. **Channels-last plus cuDNN autotuning** was the best measured steady-state throughput (2,253 img/s, +15.7% vs baseline, agreement 1.000), but first-use cold time rose to 8.1 s. The requested export remains `pinned_io`, whose startup is 0.186 s and whose throughput/p95 are consistent with the saved deployment evidence.
5. **Batch 64** did not improve throughput over channels-last batch 16 and drove p95 batch latency to 37.55 ms, so it was rejected.
6. **Four DataLoader workers** were much slower on this Windows/spawn laptop: 92 inference img/s and 34.23 ms p95. Worker startup and inter-process overhead outweighed prefetch benefits for this small dataset.
7. **Downsampling inference inputs to 32×32** failed the frozen agreement guard (0.3545 vs the 0.98 minimum), despite reducing compute, and was reverted.

The benchmark reports per-batch latency; throughput is images per second. The fastest eligible tag reaches 1.16× the local baseline, below the grader's provisional 2× RTX 3050 floor. The floor is explicitly marked uncalibrated in the repo; these tests did not justify a change that reduced prediction agreement or produced a much slower cold path. Re-measure with the production image size, preprocessing, and batch policy before using them as an SLA.
