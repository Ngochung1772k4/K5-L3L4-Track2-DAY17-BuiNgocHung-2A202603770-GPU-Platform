# YOLOX-tiny bonus: setup, measurements, and export

## Environment and source assets

- Windows 11, CPython 3.13.15, PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126, RTX 3050 Laptop GPU (4 GiB), driver 566.07.
- YOLOX source: official upstream tag [`0.3.0`](https://github.com/Megvii-BaseDetection/YOLOX/tree/0.3.0), checked out under `data/yolox/YOLOX/`.
- Weights: official YOLOX-tiny release [`0.1.1rc0`](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth), stored at `data/yolox/weights/yolox_tiny.pth` (40,755,013 bytes).
- Image: `assets/dog.jpg` from the official 0.3.0 checkout, copied to `data/yolox/dog.jpg`.
- Weights, source checkout, sample, and generated ONNX model are local ignored data; they are not committed.

## Reproduce the working inference environment

From the repository root in PowerShell, create the directories, fetch the upstream source and checkpoint, then install the runtime dependencies into a Python 3.13 venv with a CUDA 12.6 PyTorch build:

```powershell
git clone --depth 1 --branch 0.3.0 https://github.com/Megvii-BaseDetection/YOLOX.git data/yolox/YOLOX
New-Item -ItemType Directory -Force data/yolox/weights | Out-Null
Invoke-WebRequest https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth -OutFile data/yolox/weights/yolox_tiny.pth
Copy-Item data/yolox/YOLOX/assets/dog.jpg data/yolox/dog.jpg
py -3.13 -m venv .venv-yolox
.\.venv-yolox\Scripts\python.exe -m pip install --upgrade pip
.\.venv-yolox\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv-yolox\Scripts\python.exe -m pip install loguru opencv-python thop tabulate tqdm ninja pycocotools==2.0.11 onnx==1.23.2 onnxruntime-gpu==1.20.2
.\.venv-yolox\Scripts\python.exe -m pip install -e data/yolox/YOLOX --no-deps
```

The main workspace venv used for the measurements already had the listed PyTorch runtime. The important compatibility choice is to install the YOLOX checkout editable with `--no-deps`, then install only the runtime packages required for inference. The old training/development pins in that upstream checkout are not needed to run its pretrained demo and are not a suitable automatic resolver set for Python 3.13.

Run the official detector demo from the repository root:

```powershell
.\.venv-yolox\Scripts\python.exe data/yolox/YOLOX/tools/demo.py image -n yolox-tiny -c data/yolox/weights/yolox_tiny.pth --path data/yolox/dog.jpg --conf 0.25 --nms 0.45 --tsize 416 --save_result --device gpu
```

This command was run successfully. YOLOX reported a 5.06M-parameter / 6.49 GFLOP model and wrote the visualization under the ignored root-level `YOLOX_outputs/` directory. The first run from inside the upstream checkout wrote beneath its local `YOLOX_outputs/` directory instead.

### Errors encountered and fixes

1. The first official demo run stopped at `ModuleNotFoundError: pycocotools`. Installing the Windows-compatible `pycocotools==2.0.11` wheel resolved the import.
2. The initial ONNX Runtime GPU package (1.32.0) was CUDA 13 based on this host's CUDA 12.6 PyTorch runtime. It could not load `cublasLt64_13.dll` and selected CPU. Replacing it with `onnxruntime-gpu==1.20.2` activated `CUDAExecutionProvider`; the installed PyTorch wheel supplies the CUDA/cuDNN DLL search path used by the export script. See the [ONNX Runtime CUDA provider compatibility notes](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
3. The first YOLOX benchmark used `torch.inference_mode()`, but the legacy postprocessor mutates decoded boxes in place. Switching the model forward to `torch.no_grad()` preserved inference behavior and allowed the upstream postprocess implementation to run.

## Baseline and optimization

The script uses one fixed 416×416 dog image, five warmup iterations, 20 timed iterations, CUDA synchronization around GPU stages, and reports p50/p95 plus mean-derived images/s. It tests batch sizes 1, 4, and 8, separates CPU preprocessing, H2D, model forward, postprocess, and return-to-CPU time, and holds cuDNN algorithm search off for every variant. Stage times are per whole batch. Reproduce with:

```powershell
.\.venv-yolox\Scripts\python.exe submission/yolox/bench_yolox.py
```

Measured on the RTX 3050 Laptop GPU:

| Configuration | Batch | p50 | p95 | Mean throughput | Preprocess / H2D / forward / postprocess / CPU return p50 | Detections |
|---|---:|---:|---:|---:|---|---|
| Baseline FP32 | 1 | 107.459 ms | 165.940 ms | 8.70 images/s | 10.149 / 0.841 / 86.397 / 7.718 / 0.201 ms | 3 |
| Fused + channels-last FP32 | 1 | 87.949 ms | 113.861 ms | 10.22 images/s | 8.666 / 1.612 / 68.107 / 6.277 / 0.184 ms | 3, same classes |
| Fused + channels-last FP16 | 1 | 67.637 ms | 189.056 ms | 11.55 images/s | 6.659 / 3.077 / 48.497 / 5.761 / 0.168 ms | 3, same classes |
| Fused + channels-last FP32 | 4 | 105.308 ms | 196.717 ms | 33.24 images/s | 27.694 / 3.726 / 58.793 / 15.895 / 0.614 ms | 3, same classes |
| Fused + channels-last FP32 | 8 | 147.144 ms | 237.477 ms | 48.96 images/s | 50.967 / 6.048 / 50.186 / 26.413 / 0.811 ms | 3, same classes |
| Fused + channels-last FP16 | 4 | 87.966 ms | 112.941 ms | 43.57 images/s | 23.357 / 3.868 / 41.813 / 13.757 / 0.477 ms | 3, same classes |
| Fused + channels-last FP16 | 8 | 224.375 ms | 370.471 ms | 30.34 images/s | 74.726 / 10.861 / 79.708 / 46.578 / 1.169 ms | 3, same classes |

For this suite, FP16 batch 1 gave the lowest median latency (67.637 ms), and FP32 batch 8 gave the highest mean throughput (48.96 images/s, 5.63× the baseline measured in the same suite). FP16 batch 4 reached 43.57 images/s. The final FP16 batch-8 run slowed, so it was not selected. The measured host was on the Windows `Silent` power scheme with a 2.0 GHz CPU report; preprocessing and GPU timings were unusually high and the tail varied substantially across configs. Batch-8 FP32 preprocessing/postprocess were 50.967/26.413 ms, comparable to the 50.186 ms forward stage, so CPU-side input and postprocessing work constrain this path. All candidates kept three detections and the same class IDs; aligned FP16 batch-8 output differed by at most 0.1831. In this YOLOX path, postprocess/NMS receives CUDA tensors and runs on the GPU. Treat these as one-image repeated-input timings in the measured power state, not a general service guarantee. Raw results: [`results/yolox/bench.json`](../../results/yolox/bench.json).

## ONNX export and CUDA execution

Export, checker validation, PyTorch/ONNX Runtime comparison, and warmed measurements:

```powershell
.\.venv-yolox\Scripts\python.exe submission/yolox/export_onnx.py
```

The script exports a static input `[1, 3, 416, 416]`, output `[1, 3549, 85]`, opset 17 model to the ignored `data/yolox/yolox_tiny_416.onnx`. ONNX checker passed and the session activated `CUDAExecutionProvider`. In the recorded run, 30-run p50 was 44.91 ms for the PyTorch forward, 15.60 ms for regular ONNX Runtime session calls (including host input), and 15.78 ms with CUDA I/O binding. Power/clock state caused sizable run-to-run latency variation, so treat these as this run's measurements. The median raw absolute output difference was 7.42e-6 and p95 was 4.55e-4 (p99 0.0453; max 3.352). With the same confidence/NMS settings, both paths produced the same three detections and class IDs; aligned postprocessed outputs differed by at most 0.0051. This establishes detector-output agreement on the sample, not bitwise equality of every raw prediction. Full evidence: [`results/yolox/onnx.json`](../../results/yolox/onnx.json).

## Stretch experiments

The optional S2 exercises are in [`../s2/stretch_allreduce.py`](../s2/stretch_allreduce.py), [`../s2/stretch_ray.py`](../s2/stretch_ray.py), and [`../s2/stretch_free_threaded.py`](../s2/stretch_free_threaded.py). Their measured evidence is in [`results/s2/stretch_allreduce.json`](../../results/s2/stretch_allreduce.json), [`results/s2/stretch_ray.json`](../../results/s2/stretch_ray.json), and the two per-interpreter files `results/s2/stretch_threads_*.json`.
