"""Export YOLOX-tiny and compare CUDA ONNX Runtime with PyTorch."""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "data/yolox/weights/yolox_tiny.pth"
IMAGE = ROOT / "data/yolox/dog.jpg"
MODEL = ROOT / "data/yolox/yolox_tiny_416.onnx"
OUT = ROOT / "results/yolox/onnx.json"


def main():
    from yolox.data.data_augment import ValTransform
    from yolox.exp import get_exp

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the YOLOX export comparison")
    exp = get_exp(None, "yolox-tiny")
    exp.test_size = (416, 416)
    exp.test_conf = 0.25
    exp.nmsthre = 0.45
    model = exp.get_model().eval().cuda()
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    image = cv2.imread(str(IMAGE))
    sample, _ = ValTransform(legacy=False)(image, None, exp.test_size)
    x_cpu = sample[None].astype(np.float32, copy=False)
    x_gpu = torch.from_numpy(x_cpu).cuda()
    torch.backends.cudnn.benchmark = False
    with torch.no_grad():
        torch_ref_gpu = model(x_gpu).float()
    torch_ref = torch_ref_gpu.cpu().numpy()

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, x_gpu, str(MODEL), input_names=["images"], output_names=["predictions"],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    import onnx
    onnx.checker.check_model(str(MODEL))

    # Let ONNX Runtime find the CUDA/cuDNN DLLs already shipped with the active
    # PyTorch wheel on Windows.
    dll_handles = []
    if os.name == "nt":
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            dll_handles.append(os.add_dll_directory(str(torch_lib)))
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(MODEL), providers=providers)
    name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    for _ in range(5):
        session.run(None, {name: x_cpu})
    ort_times = []
    ort_out = None
    for _ in range(30):
        t0 = time.perf_counter()
        ort_out = session.run(None, {name: x_cpu})[0]
        ort_times.append((time.perf_counter() - t0) * 1000)

    # Bind both tensors to CUDA to compare the graph runtime itself, apart from
    # the host-to-device copy performed by session.run().
    gpu_input = ort.OrtValue.ortvalue_from_numpy(x_cpu, "cuda", 0)
    binding = session.io_binding()
    binding.bind_ortvalue_input(name, gpu_input)
    binding.bind_output(output_name, "cuda")
    for _ in range(5):
        session.run_with_iobinding(binding)
    binding.synchronize_outputs()
    ort_gpu_times = []
    for _ in range(30):
        t0 = time.perf_counter()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        ort_gpu_times.append((time.perf_counter() - t0) * 1000)
    ort_gpu_out = binding.copy_outputs_to_cpu()[0]

    torch_times = []
    for _ in range(5):
        with torch.no_grad():
            model(x_gpu)
    torch.cuda.synchronize()
    for _ in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x_gpu)
        torch.cuda.synchronize()
        torch_times.append((time.perf_counter() - t0) * 1000)

    diff = np.abs(torch_ref - ort_out)
    gpu_diff = np.abs(torch_ref - ort_gpu_out)
    from yolox.utils import postprocess
    with torch.no_grad():
        ref_det = postprocess(torch_ref_gpu.clone(), exp.num_classes, exp.test_conf,
                              exp.nmsthre, class_agnostic=True)[0]
        ort_det_tensor = torch.from_numpy(ort_out).to("cuda")
        ort_det = postprocess(ort_det_tensor, exp.num_classes, exp.test_conf,
                              exp.nmsthre, class_agnostic=True)[0]

    def det_array(value):
        return np.empty((0, 7), dtype=np.float32) if value is None else value.float().cpu().numpy()

    ref_det_np, ort_det_np = det_array(ref_det), det_array(ort_det)
    n = min(len(ref_det_np), len(ort_det_np))
    det_comparison = {
        "pytorch_count": int(len(ref_det_np)), "onnxruntime_count": int(len(ort_det_np)),
        "class_ids_match_in_order": bool(np.array_equal(ref_det_np[:n, 6], ort_det_np[:n, 6])),
        "max_abs_diff_aligned": float(np.max(np.abs(ref_det_np[:n] - ort_det_np[:n]))) if n else 0.0,
    }
    result = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "onnx": onnx.__version__,
        "onnxruntime": ort.__version__, "available_providers": available,
        "session_providers": session.get_providers(), "model": str(MODEL.relative_to(ROOT)),
        "opset": 17, "input_shape": list(x_cpu.shape), "output_shape": list(ort_out.shape),
        "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
        "raw_abs_diff_percentiles": {str(q): float(np.percentile(diff, q)) for q in (50, 95, 99, 99.9)},
        "cuda_io_max_abs_diff": float(gpu_diff.max()), "cuda_io_mean_abs_diff": float(gpu_diff.mean()),
        "postprocess_detection_comparison": det_comparison,
        "pytorch_p50_ms": statistics.median(torch_times),
        "pytorch_p95_ms": float(np.percentile(torch_times, 95)),
        "onnxruntime_p50_ms": statistics.median(ort_times),
        "onnxruntime_p95_ms": float(np.percentile(ort_times, 95)),
        "onnxruntime_cuda_io_p50_ms": statistics.median(ort_gpu_times),
        "onnxruntime_cuda_io_p95_ms": float(np.percentile(ort_gpu_times, 95)),
        "onnxruntime_images_s": 1000 / statistics.mean(ort_times),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved {OUT.relative_to(ROOT)}")
    if "CUDAExecutionProvider" not in session.get_providers():
        raise SystemExit("ONNX export worked, but ONNX Runtime did not activate CUDAExecutionProvider")


if __name__ == "__main__":
    main()
