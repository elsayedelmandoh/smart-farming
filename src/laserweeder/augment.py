"""Field-scale training crops.

The photos in the dataset are macro shots: the insect fills the frame. A real
camera sees the insect at 24-96 pixels in a 640x480 frame, and a model trained
on macro shots alone does not transfer to that (measured: see results). So we
paste training-set insects onto background photos at field sizes and train on
the crops the detector will really see. The test set stays untouched macro
photos and untouched synthetic frames built from held-out photos.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image

from .composites import frame

SCALES = (24, 32, 48, 64, 96)


def make_crops(root: Path, paths: list[str], labels: list[str], bgs: list[str],
               n: int = 800, seed: int = 11, canvas=(640, 480)):
    rng = random.Random(seed)
    crops, ys = [], []
    for _ in range(n):
        i = rng.randrange(len(paths))
        p, lab = paths[i], labels[i]
        s = rng.choice(SCALES)
        with Image.open(root / p) as ins, Image.open(rng.choice(bgs)) as bg:
            img, truth, _ = frame(bg, ins, s, rng, canvas)
        side = int(s * 1.6)
        x0 = max(0, min(canvas[0] - side, truth[0] - side // 2))
        y0 = max(0, min(canvas[1] - side, truth[1] - side // 2))
        crops.append(img.crop((x0, y0, x0 + side, y0 + side)))
        ys.append(lab)
    return crops, np.array(ys)
