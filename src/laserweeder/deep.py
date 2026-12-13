"""Frozen ImageNet backbone as a feature extractor.

We do not fine-tune: 880 training photos on one CPU core is not enough to
fine-tune a CNN honestly, and a frozen backbone gives features that are
reproducible in a minute. Only the linear head on top is trained here.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

_MODEL = None
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def backbone():
    global _MODEL
    if _MODEL is None:
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        _MODEL = m
    return _MODEL


def batch_from_pil(imgs, size: int = 224) -> torch.Tensor:
    arr = []
    for im in imgs:
        a = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
        arr.append((a - MEAN) / STD)
    x = np.stack(arr).transpose(0, 3, 1, 2)
    return torch.from_numpy(np.ascontiguousarray(x))


@torch.no_grad()
def embed(imgs, size: int = 224, batch: int = 8) -> np.ndarray:
    """512-d embedding per image (resnet18 global average pool)."""
    m = backbone()
    out = []
    for i in range(0, len(imgs), batch):
        out.append(m(batch_from_pil(imgs[i : i + batch], size)).numpy())
    return np.concatenate(out) if out else np.zeros((0, 512), dtype=np.float32)


def embed_paths(paths, size: int = 224, batch: int = 8) -> np.ndarray:
    out, buf = [], []
    for p in paths:
        with Image.open(p) as im:
            buf.append(im.convert("RGB"))
        if len(buf) == batch:
            out.append(embed(buf, size, batch)); buf = []
    if buf:
        out.append(embed(buf, size, batch))
    return np.concatenate(out)
