"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 16
INFER_BATCH = 64
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str, raw_uint8: bool = False):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
        self.raw_uint8 = raw_uint8

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.raw_uint8:
            # Keep source pixels compact; resize and normalize on the GPU.
            return torch.from_numpy(self.x[i].copy()).permute(2, 0, 1), int(self.y[i])
        img = Image.fromarray(self.x[i]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return self.tf(img), int(self.y[i])


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS,
                                       pin_memory=torch.cuda.is_available())


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test", raw_uint8=True), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS,
                                       pin_memory=torch.cuda.is_available())


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        # Keep losses on device during the loop; .item() synchronizes the GPU.
        losses.append(loss.detach())
        if step % 100 == 0:
            recent = torch.stack(losses[-100:]).mean().item()
            print(f"  step {step:4d}  loss {recent:.3f}")
    return torch.stack(losses).cpu().tolist()


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    model._input_mean = torch.tensor(MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    model._input_std = torch.tensor(STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return model


@torch.no_grad()
def infer_step(model, x):
    if x.dtype == torch.uint8:
        x = F.interpolate(x.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        # PIL's RGB resize rounds to byte values before ToTensor; mirror that
        # quantization so predictions agree with the frozen preprocessing path.
        x.round_().div_(255.0)
        x.sub_(model._input_mean).div_(model._input_std)
    return model(x)
