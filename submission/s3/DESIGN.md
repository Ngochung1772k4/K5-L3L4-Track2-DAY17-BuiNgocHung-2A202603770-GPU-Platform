# LogiX-VN parcel image classification at 100× scale

## 1. Application, load, and assumptions

Sorting-station clients submit a manifest of 64 parcel crop references and need a predicted class and confidence. The repo has no production traffic telemetry, so the design assumes **25 requests/s average** and **125/s peak** during a four-hour dispatch window (peak-to-average 5×); that is 1,600 versus 8,000 images/s. The 100× framing is a planning target from a prototype used by one operator, not an observed user count. The end-to-end objective is p95 ≤250 ms. Validate these assumptions with camera payloads and a production-like load test before deployment.

## 2. Bottlenecks and measured evidence

S1 trained and served ResNet-18 on an RTX 3050 Laptop GPU. The baseline profile spent a median 5.90 ms waiting for data and 21.12 ms transferring/computing per step. Removing per-step `.item()` synchronization improved train throughput by 30.4%. The final `pinned_io` path transfers compact uint8 source frames and moves bilinear resize, byte rounding, and normalization to the GPU; with batch 64 it reached **8,078.64 images/s**, p95 **6.7786 ms per 64-image batch**, and **99.6%** prediction agreement. The agreement remains above the frozen 98% guard. The latency is per 64-image batch, so the tier's capacity for 64-image requests is images/s divided by 64, or **126.2288 requests/s per replica**. S1's 0.1551 s cold figure is model preparation plus its first batch in an already-running local Python process; it does not include Kubernetes scheduling or pulling an image.

S2 provides two useful signals. On the local exported trace (seed 1947, measured S1 cold value), the CPU policy waited p95 210 s because simulated CPU tops at 15%, below its 60% HPA target; the queue policy waited p95 1 s and spent 615 worker-seconds versus 296 for CPU. Its 30-second downscale hold and trend forecast avoid sacrificing the queue SLO for a small worker count. Stress replays with 10–40 s worker cold starts still show p95 wait in the seconds-to-teens; surprise bursts can outrun a cold GPU. Use a durable queue and scheduled pre-warming for known dispatch windows, not CPU as the GPU scale signal.

## 3. Sizing and headroom

For each tier, `replicas = ceil(λ × share / (X × ρ))`; Little's law gives `L = λW`.

| Tier | λ peak | X per replica | ρ | Peak replicas | W | L at peak | Cold-start headroom λ·T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU validation/queue gateway | 125 manifest req/s | 250 req/s (planning estimate) | 0.70 | ceil(125/175) = **1** | 0.010 s (estimate) | **1.25** requests | 125×5 = **625** requests |
| GPU ResNet-18 | 125 requests/s; 64 crops each | 8,078.64/64 = 126.2288 req/s (measured) | 0.70 | ceil(125/(126.2288×0.70)) = **2** | 0.0067786 s (measured p95/batch) | **0.847** requests | 125×40 = **5,000** requests (320,000 images) |

The CPU capacity and 10 ms latency are sizing assumptions to load-test; no CPU gateway benchmark exists in this repo. The gateway validates manifests and queue metadata, while image objects stay in object storage. The GPU service keeps one replica as the off-peak minimum and schedules two before the assumed 08:00–12:00 Asia/Ho_Chi_Minh dispatch window. A 40 s scale-out start is a conservative infrastructure assumption for scheduling, image/model availability, and readiness; it is deliberately distinct from S1's local 0.1551 s model-only measurement. At 125 requests/s the queue must be able to buffer the 5,000-request headroom, but buffering alone does not meet 250 ms. Pre-warm at least 10 minutes before known peaks and alert/hold traffic for unexpected bursts.

## 4. Request path and scaling

```mermaid
flowchart LR
  client[Sorting station\n64 crop manifest] --> gateway[CPU gateway\nvalidate + enqueue]
  gateway --> queue[(Durable queue\nrequest ID / retry)]
  queue --> gpu[GPU inference\nResNet-18 batch 64]
  gpu --> result[Class + confidence]
  gpu -. low confidence .-> review[Manual review lane]
```

The gateway is a CPU Deployment: CPU utilization and request rate are suitable signals for validation work. The model Deployment scales on queue depth and oldest-message age, with a KEDA Prometheus trigger and a cron pre-warm trigger. CPU utilization is explicitly not the GPU signal: the S2 replay's GPU-bound worker could have a growing queue at only 15% simulated CPU. Keep a 120-second cooldown to avoid downscale/restart churn. Return a review-required status instead of silently accepting uncertain predictions.

## 5. GPU allocation, availability, and queueing

Use one dedicated NVIDIA T4 per inference replica. S1's model fits the local 4 GiB GPU, and dedicated GPUs give predictable latency; time-slicing or MPS could raise throughput per GPU but would make tail-latency and memory isolation harder to reason about. The design maps one T4 to one `g4dn.xlarge` in AWS us-east-1. Keep inference as a high-priority Kueue workload with a 16-GPU namespace quota; cap retraining and experiments at one GPU and let them yield capacity to inference. Run at least two failure domains for the GPU node pool, keep the model artifact cached, and use readiness only after weights are loaded and a test inference succeeds.

The manifests are illustrative Kubernetes/KEDA resources, not applied to a live cluster. Replace the example image, configure the queue and Prometheus metric, install the NVIDIA device plugin/KEDA, and provision the node labels before applying them.

## 6. Cost and cheaper alternative

The planning rate is **$0.526 per T4 instance-hour** for one on-demand `g4dn.xlarge` in us-east-1 (one NVIDIA T4, 4 vCPU, 16 GiB). AWS identifies G4dn as T4 instances for inference; the current price snapshot is linked below. At one warm replica for 24 off-peak/average hours plus a second replica for four peak hours, that is **24 GPU-h/day minimum** and **28 GPU-h/day on the modeled peak day**. GPU-only cost is $12.624/day minimum and $14.728/day peak. At 25 requests/s average, the peak-day GPU-only estimate is **$0.00682 per 1,000 64-image requests**. CPU gateway, EKS/control plane, queue, disks, data transfer, taxes, and idle node overhead are excluded; re-check regional list pricing before budget approval.

A cheaper alternative is CPU-only ONNX/int8 inference on `c7i.large` at a snapshot rate of about $0.0892/h. It is 83% cheaper per node, but has no measured ResNet-18 capacity here. To beat the T4's cost per request at the same utilization, one CPU node must sustain at least `(0.0892/0.526) × 126.2288 ≈ 21.4` 64-image requests/s. At that break-even point nine CPU nodes are needed for 125 req/s, costing about $0.803/h versus two T4 instances at $1.052/h. The CPU option likely has worse p95 and needs an accuracy/throughput benchmark; if it misses 21.4 req/s or the 250 ms SLO, its apparent per-node savings disappear.

Price/spec references (captured 2026-12-01): [AWS EC2 G4 family](https://aws.amazon.com/ec2/instance-types/g4/) and [us-east-1 g4dn.xlarge pricing snapshot](https://compute.info/vm/aws/g4dn-xlarge/), [c7i.large pricing snapshot](https://compute.info/vm/aws/c7i-large/).

## 7. Failure modes and response

1. **Blur/dark crop produces a confident wrong class:** monitor confidence, unknown/review rate by camera/depot, and class-distribution drift; route uncertain parcels to manual sorting and quarantine a bad camera feed.
2. **Hot depot partition:** compare per-shard depth, oldest-message age, and processing counts; alert above 1.25× max-to-mean imbalance; shard on a stable full parcel ID and replay idempotently.
3. **GPU OOM or weights fail to load:** alert on CUDA OOM/model-load errors and readiness failures; remove the pod from service, retry queued work on healthy replicas, cap batches at 64, and roll back the artifact.
4. **New model shifts labels/confidence:** compare pinned model digest, canary agreement, and per-class confidence histograms; stop rollout and restore the last-known-good digest, sending uncertain work to review.

## 8. What to verify before launch

Load-test gateway capacity and end-to-end p95 with real camera payloads; confirm single-batch versus dynamic-batch throughput on the cloud T4; measure actual pod cold start and adjust the 40 s headroom; validate the queue's retention/idempotency and the KEDA query; and use the billing API for the target region. The design is numerically consistent with the included S1/S2 results, while the peak traffic and CPU-tier capacity remain explicit assumptions.
