"""Synthetic field frames: a real insect photo pasted onto a real leaf photo at
a known size and position, so detection and aiming can be measured against
ground truth that a camera on a bench could never give us.

The ground-truth target is the centre of the pasted patch. The patch is a
centre crop of a macro photo, so the insect sits near that centre but not
exactly on it; that offset is a known bias in the aim-error numbers and is
listed with the limitations.
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw, ImageFilter


def centre_square(im: Image.Image, frac: float = 0.7) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    s = int(min(w, h) * frac)
    x0 = (w - s) // 2
    y0 = (h - s) // 2
    return im.crop((x0, y0, x0 + s, y0 + s))


def _feather(side: int) -> Image.Image:
    mask = Image.new("L", (side * 4, side * 4), 0)
    d = ImageDraw.Draw(mask)
    d.ellipse((side, side, side * 3, side * 3), fill=255)
    return mask.resize((side, side), Image.LANCZOS).filter(ImageFilter.GaussianBlur(side * 0.04))


def frame(bg: Image.Image, insect: Image.Image | None, size_px: int,
          rng: random.Random, canvas=(640, 480)):
    """Return (PIL frame, (cx, cy) truth centre or None, patch box)."""
    W, H = canvas
    b = bg.convert("RGB")
    scale = max(W / b.width, H / b.height)
    b = b.resize((max(W, int(b.width * scale)), max(H, int(b.height * scale))), Image.LANCZOS)
    left = rng.randint(0, b.width - W)
    top = rng.randint(0, b.height - H)
    out = b.crop((left, top, left + W, top + H)).copy()
    if insect is None:
        return out, None, None
    patch = centre_square(insect).resize((size_px, size_px), Image.LANCZOS)
    m = max(8, size_px // 2)
    cx = rng.randint(m, W - m)
    cy = rng.randint(m, H - m)
    x0, y0 = cx - size_px // 2, cy - size_px // 2
    out.paste(patch, (x0, y0), _feather(size_px))
    return out, (cx, cy), (x0, y0, x0 + size_px, y0 + size_px)
