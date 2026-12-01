# Lab 17 — GPU platform report

## 1. Student and environment

- **Name/ID:** BuiNgocHung / 2A202603770 (from this repository's directory name and `submission/student.txt`).
- **Class:** K5 · L3/L4 · Track 2.
- **Local repository:** `K5-L3L4-Track2-DAY17-BuiNgocHung-2A202603770-GPU-Platform`.
- **Email, LMS repository URL, and scheduled Day17 class date:** not present in the local workspace, so they are not guessed here.
- **S1 source:** real local GPU measurement, not the CPU fallback fixture.
- **Environment:** Windows 11, Python 3.13.15, 12 logical CPUs, `spawn`, NVIDIA RTX 3050 Laptop GPU (4 GiB), driver 566.07, CUDA 12.6, PyTorch 2.14.1+cu126.

## 2. Summary

The baseline GPU profile measured 5.90 ms median data wait and 21.12 ms transfer plus compute per step. Removing per-step loss synchronization raised training throughput to 1,029 img/s; the best valid training candidate reached 1,081 img/s (**1.37×** baseline), while the final `pinned_io` export trained at 1,064 img/s. That inference path transfers compact uint8 frames, resizes and normalizes on the GPU, and uses batch 64; it measured 8,079 img/s, p95 6.78 ms per batch, 0.155 s cold start, and 0.996 prediction agreement (**4.15×** baseline throughput). The agreement guard is 0.98. Four loader workers and 32×32 model input were rejected for speed or agreement.

For S2, the matrix completed all 12 cells; the top mode was processes for W1 (3.32×), threads for W2 (6.80×), and async for W3 (8.08×). Stable parcel-ID sharding handled all 6,000 parcels exactly once with 1.02× imbalance. On the local replay, queue scaling cut p95 wait from 210 s to 1 s versus CPU scaling.

## 3. Results and evidence

### CP1 — Environment

See [`results/env.json`](../../results/env.json), [`results/local.json`](../../results/local.json), and [`submission/student.txt`](../../submission/student.txt).

### CP2 — Single-GPU pipeline

See [`STACK.md`](../../submission/s1/STACK.md), [`OPTIMISE.md`](../../submission/s1/OPTIMISE.md), [`results/s1.json`](../../results/s1.json), the [profile summary](../../results/s1/profile_baseline_summary.json), and the [raw pinned I/O result](../../results/s1/bench_pinned_io.json). `results/s1/bench_*.json` retains every attempted tag, including the rejected 32×32 candidate whose agreement was 0.3545.

### CP3 — Parallelism

Initial predictions were committed before measurement (`9240a0c`). See [`predictions.yaml`](../../submission/s2/predictions.yaml), [`FINDINGS.md`](../../submission/s2/FINDINGS.md), [`matrix.json`](../../results/s2/matrix.json), and [`scale_w1_processes.json`](../../results/s2/scale_w1_processes.json). Process-pool creation is guarded for Windows `spawn`; async work is semaphore-bounded and preserves task order.

### CP4 — Sharding and autoscaling

See [`shard.json`](../../results/s2/shard.json), [`results/s2.json`](../../results/s2.json), and [`queue_cold_sweep.json`](../../results/s2/queue_cold_sweep.json). In the exported seed-1947 replay, CPU policy p95 wait was 210 s / 296 worker-seconds / 50,165.2 simulated cost units; queue policy was 1 s / 615 worker-seconds / 615 cost units. The queue cost is worker-seconds plus the configured penalty for task-seconds beyond a 2-second wait; these are simulator units, not cloud dollars.

### CP5 — Scale design

See [`DESIGN.md`](../../submission/s3/DESIGN.md), [`design.yaml`](../../submission/s3/design.yaml), and the three files in [`manifests/`](../../submission/s3/manifests/). The design assumes 25 average and 125 peak requests/s, where each request contains 64 crop references. It plans one CPU gateway replica and two dedicated T4 replicas at peak, with a durable queue and scheduled pre-warming. The traffic, CPU-tier capacity, infrastructure cold start, and end-to-end SLO are explicitly planning assumptions, not production telemetry.

## 4. Technical decisions

- Remove `.item()` synchronization from every training step; transfer collected losses to CPU once per epoch.
- Use pinned batches plus non-blocking host-to-device transfers for the requested `pinned_io` configuration.
- Use Python's stable BLAKE2b over the full parcel ID; built-in `hash()` varies across spawned processes and depot-only keys skew the distribution.
- Estimate queue demand from served work and backlog growth; forecast a positive ramp across worker cold start, count pending workers, and delay scale-down.
- Keep the model pod's readiness false until weights are loaded and the health endpoint can serve; scale the GPU tier on queue depth, not CPU.

## 5. Issues and limitations

The default Windows console encoding (`cp1252`) could not print some CLI chart characters; rerunning with `PYTHONIOENCODING=utf-8` fixed the display and did not alter measurements. Four DataLoader processes were slower because Windows spawn overhead dominated this dataset. cuDNN channels-last increased throughput to 2,253 img/s but added 8.1 s to the first-use path. Resizing inference to 32×32 failed the FP32 agreement guard, so it was removed.

The final public self-check reports **67/67 scripted points**. The `pinned_io` run measures 4.15× baseline and 0.996 agreement, exceeding the provisional 2× RTX 3050 inference floor; the repo marks this floor uncalibrated. S3 consistency passes **19/19** and status reports **14/14** deliverables. TA-judged points have not been scored.

The AWS/Kubernetes manifests remain design examples and were not applied to a live cluster. After the AWS session was renewed, a private bucket was created in `ap-southeast-2` and the `pinned_io` evidence bundle was uploaded under `lab17/s1/pinned_io/`: the run and baseline JSON, exported summary, pipeline source, S1 stack/optimization notes, and baseline profile summary. SHA-256 checks matched for all seven objects; uploads use AES256 server-side encryption, and bucket public access is blocked with bucket-owner-enforced ownership. Email, LMS URL, scheduled class date, and LMS submission details were unavailable locally. Codex assisted with code, analysis, and report drafting; benchmark and checker outputs are from this workspace and should be reviewed before external submission.

## 6. Self-assessment by checkpoint

| Checkpoint | Result |
|---|---|
| CP1 | GPU environment, local environment, dataset, and student ID evidence present. |
| CP2 | Baseline/profile, multiple tagged runs, loss-safe optimization, 4.15× inference throughput, and `pinned_io` export present. |
| CP3 | Predictions committed first, matrix 12/12, spawn demo, scale curve, Amdahl analysis, and findings present. |
| CP4 | Stable balanced shard, CPU/queue replay, and cold-start sweep present. |
| CP5 | Two-tier design, formula/evidence consistency, cost model, failure modes, and three manifests present; checker 19/19. |

## 7. Bonus and optional stretch

### YOLOX-tiny bonus

See [`SETUP-yolox.md`](../../submission/yolox/SETUP-yolox.md), [`bench_yolox.py`](../../submission/yolox/bench_yolox.py), [`export_onnx.py`](../../submission/yolox/export_onnx.py), and the result files under [`results/yolox/`](../../results/yolox/). The official YOLOX 0.3.0 demo ran on the RTX 3050 with official tiny weights. In the final synchronized 20-repeat suite, FP32 batch 8 reached 48.96 images/s versus 8.70 for the batch-1 FP32 baseline; detection count/classes stayed unchanged. The host was in Windows `Silent` power mode and absolute timings varied substantially, as recorded in `SETUP-yolox.md`. The opset-17 ONNX model passed checker validation and ran with `CUDAExecutionProvider`; ONNX Runtime and PyTorch postprocessing both returned the same three detections/classes, with 0.0051 max aligned output difference. Raw tensors are numerically close in most elements (p95 abs error 4.55e-4) but not bitwise equal (max abs error 3.352).

### S2 stretch

See [`STRETCH.md`](../../submission/s2/STRETCH.md) and the associated `results/s2/stretch_*.json` evidence. Gloo all-reduce ran with 2/4 CPU ranks; Ray local processed 6,000 parcels exactly once and measured 1.879 s versus 1.889 s for the process reference; the free-threaded Python 3.14.5 run reached 6.33× on W1 with eight threads, while regular Python 3.13 stayed near 1×. All workload outputs matched.

## 8. References

- Repo instructions/data and raw measurements: [`CHECKPOINTS.md`](../../CHECKPOINTS.md), `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, and the linked result files above.
- GPU instance family/specification and planning prices: [AWS EC2 G4](https://aws.amazon.com/ec2/instance-types/g4/), [g4dn.xlarge price snapshot](https://compute.info/vm/aws/g4dn-xlarge/), and [c7i.large price snapshot](https://compute.info/vm/aws/c7i-large/). Rates are estimates for us-east-1 and must be checked again before deployment.
- Bonus runtime references: [official YOLOX 0.3.0 source](https://github.com/Megvii-BaseDetection/YOLOX/tree/0.3.0), [YOLOX tiny weights release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0), [ONNX Runtime CUDA provider compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), and [Ray Windows support notes](https://docs.ray.io/en/latest/ray-overview/installation.html).
