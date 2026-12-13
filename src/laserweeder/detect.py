"""Turn a frame into a short list of things worth aiming at.

Two stages, because a CNN over every sliding window is too slow on a CPU:
  1. a cheap centre-surround saliency pass proposes a few boxes (numpy only);
  2. the frozen-backbone classifier scores each proposed box.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage

from .deep import embed
from .taxa import ROLE


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels
    label: str
    class_prob: float
    pest_prob: float
    fire: bool = False
    pan_deg: float | None = None
    tilt_deg: float | None = None
    aim_error_mm: float | None = None

    @property
    def centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return ndimage.gaussian_filter(a, sigma=(sigma, sigma, 0) if a.ndim == 3 else sigma)


def saliency(rgb: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Centre-surround contrast: what stands out from its own surroundings."""
    a = rgb.astype(np.float32) / 255.0
    diff = np.abs(a - _blur(a, sigma)).sum(axis=2)
    diff = _blur(diff, 2.0)
    d = (diff - diff.mean()) / (diff.std() + 1e-6)
    return d


def propose(img: Image.Image, max_boxes: int = 12, min_area: int = 60,
            z: float = 1.2) -> list[tuple[int, int, int, int]]:
    rgb = np.asarray(img.convert("RGB"))
    s = saliency(rgb)
    mask = s > z
    mask = ndimage.binary_opening(mask, np.ones((3, 3)))
    mask = ndimage.binary_closing(mask, np.ones((7, 7)))
    mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    if n == 0:
        return []
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if w * h < min_area:
            continue
        area = float((lab[sl] == i).sum())
        boxes.append((area, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    boxes.sort(reverse=True)
    out = []
    H, W = rgb.shape[:2]
    for area, x0, y0, x1, y1 in boxes[: max_boxes * 2]:
        # square the box around its centre, with a little context for the classifier
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = max(x1 - x0, y1 - y0) * 1.6
        side = max(side, 32)
        x0 = int(max(0, min(W - 2, cx - side / 2)))
        y0 = int(max(0, min(H - 2, cy - side / 2)))
        x1 = int(min(W, x0 + side))
        y1 = int(min(H, y0 + side))
        out.append((x0, y0, x1, y1))
    return _nms(out, 0.4)[:max_boxes]


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua else 0.0


def _nms(boxes, thr: float) -> list:
    keep = []
    for b in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if all(_iou(b, k) < thr for k in keep):
            keep.append(b)
    return keep


def classify(img: Image.Image, boxes, clf, fire_threshold: float = 0.9,
             size: int = 224) -> list[Detection]:
    if not boxes:
        return []
    crops = [img.crop(b).convert("RGB") for b in boxes]
    F = embed(crops, size=size)
    proba = clf.predict_proba(F)
    classes = list(clf.classes_)
    pest_idx = [i for i, c in enumerate(classes) if ROLE[c] == "pest"]
    out = []
    for box, p in zip(boxes, proba):
        k = int(np.argmax(p))
        pest_p = float(p[pest_idx].sum())
        out.append(Detection(box=box, label=classes[k], class_prob=float(p[k]),
                             pest_prob=pest_p, fire=pest_p >= fire_threshold))
    return out


def run_frame(img: Image.Image, clf, fire_threshold: float = 0.9,
              max_boxes: int = 12, size: int = 224) -> tuple[list[Detection], dict]:
    t0 = time.perf_counter()
    boxes = propose(img, max_boxes=max_boxes)
    t1 = time.perf_counter()
    dets = classify(img, boxes, clf, fire_threshold, size=size)
    t2 = time.perf_counter()
    dets.sort(key=lambda d: d.pest_prob, reverse=True)
    timing = {
        "propose_ms": (t1 - t0) * 1000,
        "classify_ms": (t2 - t1) * 1000,
        "total_ms": (t2 - t0) * 1000,
        "n_proposals": len(boxes),
    }
    return dets, timing
