"""Image features, in numpy only.

The point of hand-written features is that the whole thing trains on one CPU
core in seconds and has no model-download dependency. HOG carries the shape of
the insect, LBP carries the texture of the leaf/insect surface, and the colour
block keeps the model honest about "is this green plant or not".
"""
from __future__ import annotations

import numpy as np
from PIL import Image

WINDOW = 64


def to_rgb_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def _gray(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def hog(gray: np.ndarray, cell: int = 8, bins: int = 9) -> np.ndarray:
    """Classic HOG: signed-free 0..180 gradients, 2x2 block L2-norm."""
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    h, w = gray.shape
    ch, cw = h // cell, w // cell
    b = np.minimum((ang / (180.0 / bins)).astype(np.int32), bins - 1)
    hist = np.zeros((ch, cw, bins), dtype=np.float32)
    m = mag[: ch * cell, : cw * cell].reshape(ch, cell, cw, cell)
    bi = b[: ch * cell, : cw * cell].reshape(ch, cell, cw, cell)
    for di in range(cell):
        for dj in range(cell):
            mm = m[:, di, :, dj]
            ii = bi[:, di, :, dj]
            for k in range(bins):
                hist[:, :, k] += np.where(ii == k, mm, 0.0)
    # 2x2 blocks over cells, L2 normalised
    out = []
    for i in range(ch - 1):
        for j in range(cw - 1):
            blk = hist[i : i + 2, j : j + 2, :].ravel()
            out.append(blk / (np.linalg.norm(blk) + 1e-6))
    return np.concatenate(out)


def _shift_codes(gray: np.ndarray) -> np.ndarray:
    g = gray
    c = g[1:-1, 1:-1]
    codes = np.zeros_like(c, dtype=np.uint8)
    neigh = [
        g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:],
        g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1],
        g[2:, :-2], g[1:-1, :-2],
    ]
    for k, nb in enumerate(neigh):
        codes |= ((nb > c).astype(np.uint8) << k)
    return codes


def _uniform_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.int32)
    nxt = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        trans = sum(1 for i in range(8) if bits[i] != bits[(i + 1) % 8])
        if trans <= 2:
            lut[code] = nxt
            nxt += 1
        else:
            lut[code] = 58
    return lut


_UNIFORM = _uniform_lut()


def lbp_hist(gray: np.ndarray, bins: int = 59) -> np.ndarray:
    codes = _UNIFORM[_shift_codes(gray)]
    hist = np.bincount(codes.ravel(), minlength=bins).astype(np.float32)
    return hist / (hist.sum() + 1e-6)


def colour(rgb: np.ndarray, bins: int = 8) -> np.ndarray:
    feats = []
    for k in range(3):
        h = np.histogram(rgb[..., k], bins=bins, range=(0, 1))[0].astype(np.float32)
        feats.append(h / (h.sum() + 1e-6))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = (mx - mn) / (mx + 1e-6)
    exg = 2 * g - r - b  # excess green: separates foliage from insect cuticle
    feats.append(np.array([
        sat.mean(), sat.std(), mx.mean(), mx.std(),
        exg.mean(), exg.std(), (exg > 0.08).mean(), (sat < 0.12).mean(),
    ], dtype=np.float32))
    return np.concatenate(feats)


def describe(img: Image.Image, window: int = WINDOW) -> np.ndarray:
    img = img.convert("RGB").resize((window, window), Image.BILINEAR)
    rgb = to_rgb_array(img)
    gray = _gray(rgb)
    return np.concatenate([hog(gray), lbp_hist(gray), colour(rgb)])


def describe_many(imgs, window: int = WINDOW) -> np.ndarray:
    return np.stack([describe(im, window) for im in imgs]) if imgs else np.zeros((0, 1))
