# Lab 17 — GPU platform report

## 1. Student and environment

- **Name/ID:** BuiNgocHung / 2A202603770 (from this repository's directory name and `submission/student.txt`).
- **Class:** K5 · L3/L4 · Track 2.
- **Local repository:** `K5-L3L4-Track2-DAY17-BuiNgocHung-2A202603770-GPU-Platform`.
- **Email, LMS repository URL, and scheduled Day17 class date:** not present in the local workspace, so they are not guessed here.
- **S1 source:** real local GPU measurement, not the CPU fallback fixture.
- **Environment:** Windows 11, Python 3.13.15, 12 logical CPUs, `spawn`, NVIDIA RTX 3050 Laptop GPU (4 GiB), driver 566.07, CUDA 12.6, PyTorch 2.14.1+cu126.

## 2. Summary

The baseline GPU profile measured 5.90 ms median data wait and 21.12 ms transfer plus compute per step. Keeping per-step loss tensors on the GPU raised training throughput 30.4% to 1,029 img/s. Pinned memory and non-blocking copies produced the requested `pinned_io` export at 2,065 img/s, p95 4.76 ms per batch, 0.186 s cold start, and 1.000 prediction agreement. Additional experiments found channels-last at 2,253 img/s but with 8.1 s cold start; batch64, four loader workers, and 32×32 inference were rejected for latency, throughput, or agreement.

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

See [`DESIGN.md`](../../submission/s3/DESIGN.md), [`design.yaml`](../../submission/s3/design.yaml), and the three files in [`manifests/`](../../submission/s3/manifests/). The design assumes 20 average and 100 peak requests/s, where each request contains 16 images. It plans one CPU gateway replica and two dedicated T4 replicas at peak, with a durable queue and scheduled pre-warming. The traffic, CPU-tier capacity, infrastructure cold start, and end-to-end SLO are explicitly planning assumptions, not production telemetry.

## 4. Technical decisions

- Remove `.item()` synchronization from every training step; transfer collected losses to CPU once per epoch.
- Use pinned batches plus non-blocking host-to-device transfers for the requested `pinned_io` configuration.
- Use Python's stable BLAKE2b over the full parcel ID; built-in `hash()` varies across spawned processes and depot-only keys skew the distribution.
- Estimate queue demand from served work and backlog growth; forecast a positive ramp across worker cold start, count pending workers, and delay scale-down.
- Keep the model pod's readiness false until weights are loaded and the health endpoint can serve; scale the GPU tier on queue depth, not CPU.

## 5. Issues and limitations

The default Windows console encoding (`cp1252`) could not print some CLI chart characters; rerunning with `PYTHONIOENCODING=utf-8` fixed the display and did not alter measurements. Four DataLoader processes were slower because Windows spawn overhead dominated this dataset. cuDNN channels-last increased throughput to 2,253 img/s but added 8.1 s to the first-use path. Resizing inference to 32×32 failed the FP32 agreement guard, so it was removed.

The final public self-check reports **64/67 scripted points**. S1 inference reaches 1.16× baseline, below the provisional 2× RTX 3050 floor; the repo explicitly marks this floor uncalibrated. The highest-throughput eligible experiment was not the requested export and had a much longer cold path. S3's consistency checker passes **19/19** and the status command reports **14/14** deliverables. TA-judged points have not been scored.

The AWS/Kubernetes manifests are design examples and were not applied to a live cluster. Email, LMS URL, scheduled class date, cloud account, remote push target, and LMS submission details were unavailable locally. Codex assisted with code, analysis, and report drafting; benchmark and checker outputs are from this workspace and should be reviewed before external submission.

## 6. Self-assessment by checkpoint

| Checkpoint | Result |
|---|---|
| CP1 | GPU environment, local environment, dataset, and student ID evidence present. |
| CP2 | Baseline/profile, four initial tagged runs plus later experiments, loss-safe optimization, and `pinned_io` export present; inference speed floor remains short. |
| CP3 | Predictions committed first, matrix 12/12, spawn demo, scale curve, Amdahl analysis, and findings present. |
| CP4 | Stable balanced shard, CPU/queue replay, and cold-start sweep present. |
| CP5 | Two-tier design, formula/evidence consistency, cost model, failure modes, and three manifests present; checker 19/19. |

## 7. References

- Repo instructions/data and raw measurements: [`CHECKPOINTS.md`](../../CHECKPOINTS.md), `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, and the linked result files above.
- GPU instance family/specification and planning prices: [AWS EC2 G4](https://aws.amazon.com/ec2/instance-types/g4/), [g4dn.xlarge price snapshot](https://compute.info/vm/aws/g4dn-xlarge/), and [c7i.large price snapshot](https://compute.info/vm/aws/c7i-large/). Rates are estimates for us-east-1 and must be checked again before deployment.
