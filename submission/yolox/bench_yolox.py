"""Small, reproducible YOLOX-tiny GPU benchmark for the Lab 17 bonus.

Run from the repo root with the prepared .venv:
    .venv/Scripts/python.exe submission/yolox/bench_yolox.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from yolox.exp import get_exp
from yolox.utils import fuse_model, postprocess
from yolox.data.data_augment import ValTransform


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "data/yolox/weights/yolox_tiny.pth"
DEFAULT_IMAGE = ROOT / "data/yolox/dog.jpg"
OUT = ROOT / "results/yolox/bench.json"


def load_model(weights: Path, *, fuse: bool, channels_last: bool, fp16: bool):
    exp = get_exp(None, "yolox-tiny")
    exp.test_size = (416, 416)
    exp.test_conf = 0.25
    exp.nmsthre = 0.45
    model = exp.get_model()
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval().cuda()
    if fuse:
        model = fuse_model(model)
    if fp16:
        model.half()
    if channels_last:
        model.to(memory_format=torch.channels_last)
    return model, exp


def detections_cpu(dets):
    if not dets:
        return np.empty((0, 7), dtype=np.float32)
    cpu_dets = [np.empty((0, 7), dtype=np.float32) if det is None
                else det.detach().float().cpu().numpy() for det in dets]
    # Transfer every image's detections for an honest batch end-to-end time;
    # compare the first repeated input to the single-image baseline below.
    return cpu_dets[0]


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict:
    n = min(len(reference), len(candidate))
    max_abs = float(np.max(np.abs(reference[:n] - candidate[:n]))) if n else 0.0
    same_classes = bool(np.array_equal(reference[:n, 6], candidate[:n, 6]))
    return {"baseline_detections": int(len(reference)), "candidate_detections": int(len(candidate)),
            "class_ids_match_in_order": same_classes, "max_abs_diff_aligned": max_abs,
            "detection_count_delta": int(len(candidate) - len(reference))}


def benchmark(name: str, model, exp, image: np.ndarray, *, channels_last: bool, fp16: bool,
              batch_size: int, warmup: int, repeats: int) -> dict:
    preproc = ValTransform(legacy=False)
    frames = {"preprocess_ms": [], "h2d_ms": [], "forward_ms": [], "postprocess_ms": [], "return_cpu_ms": []}
    last = np.empty((0, 7), dtype=np.float32)

    def once():
        nonlocal last
        t0 = time.perf_counter()
        img = np.stack([preproc(image, None, exp.test_size)[0]
                        for _ in range(batch_size)])
        frames["preprocess_ms"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        tensor = torch.from_numpy(img).cuda(non_blocking=True)
        if fp16:
            tensor = tensor.half()
        if channels_last:
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        torch.cuda.synchronize()
        frames["h2d_ms"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        # YOLOX's postprocess mutates box coordinates in place; no_grad creates
        # ordinary tensors compatible with that legacy implementation.
        with torch.no_grad():
            output = model(tensor)
        torch.cuda.synchronize()
        frames["forward_ms"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        result = postprocess(output, exp.num_classes, exp.test_conf, exp.nmsthre, class_agnostic=True)
        torch.cuda.synchronize()
        frames["postprocess_ms"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        last = detections_cpu(result)
        frames["return_cpu_ms"].append((time.perf_counter() - t0) * 1000)

    # Warm up with real postprocessing so kernels and allocator state are ready.
    for _ in range(warmup):
        once()
    frames = {k: [] for k in frames}
    torch.cuda.synchronize()
    total = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        once()
        total.append((time.perf_counter() - t0) * 1000)
    result = {"name": name, "batch_size": batch_size, "warmup": warmup, "repeats": repeats,
              "p50_ms": round(statistics.median(total), 3),
              "p95_ms": round(float(np.percentile(total, 95)), 3),
              "images_s": round(1000.0 * batch_size / statistics.mean(total), 2),
              "stages_p50_ms": {k: round(statistics.median(v), 3) for k, v in frames.items()},
              "detections": last.tolist()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("YOLOX bonus benchmark requires a CUDA GPU")
    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"could not read image: {args.image}")

    configs = [
        ("baseline_fp32_b1", False, False, False, 1),
        ("fused_channels_last_fp32_b1", True, True, False, 1),
        ("fused_channels_last_fp16_b1", True, True, True, 1),
        ("fused_channels_last_fp32_b4", True, True, False, 4),
        ("fused_channels_last_fp32_b8", True, True, False, 8),
        ("fused_channels_last_fp16_b4", True, True, True, 4),
        ("fused_channels_last_fp16_b8", True, True, True, 8),
    ]
    results = []
    for name, fuse, channels_last, fp16, batch_size in configs:
        # Keep algorithm selection fixed across variants; the first-use search
        # can dominate a short run and make the candidate comparison unstable.
        torch.backends.cudnn.benchmark = False
        model, exp = load_model(args.weights, fuse=fuse, channels_last=channels_last, fp16=fp16)
        try:
            results.append(benchmark(name, model, exp, image, channels_last=channels_last, fp16=fp16,
                                     batch_size=batch_size, warmup=args.warmup, repeats=args.repeats))
        except Exception as exc:
            results.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
        del model
        torch.cuda.empty_cache()

    baseline = np.asarray(results[0].get("detections", []), dtype=np.float32).reshape(-1, 7)
    for item in results:
        if "detections" in item:
            item["agreement_to_baseline"] = compare(baseline, np.asarray(item["detections"], dtype=np.float32).reshape(-1, 7))
        item.pop("detections", None)
    out = {"python": __import__("sys").version.split()[0], "torch": torch.__version__,
           "torchvision": __import__("torchvision").__version__,
           "gpu": torch.cuda.get_device_name(0), "image": str(args.image.relative_to(ROOT)),
           "weights": str(args.weights.relative_to(ROOT)), "input_size": [416, 416], "results": results}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for row in results:
        print(row)
    print(f"saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
