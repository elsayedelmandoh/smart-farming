#!/usr/bin/env python3
"""Pick the fire threshold from measurement, not from taste.

For a range of thresholds, how often does the pipeline fire on an empty frame,
how often on a frame that holds only something we must not hit, and how often
on a frame that really holds a pest.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from laserweeder.composites import frame  # noqa: E402
from laserweeder.detect import run_frame  # noqa: E402
from laserweeder.model import load_manifest, train_final  # noqa: E402
from laserweeder.taxa import ROLE  # noqa: E402

THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995]


def main() -> int:
    root = ROOT
    fit = train_final(root)
    clf = fit["clf"]
    by_class: dict[str, list[str]] = {}
    for p, y in zip(fit["paths_test"], fit["y_test"]):
        by_class.setdefault(y, []).append(str(root / p))
    bgs = sorted(str(root / m["path"]) for m in load_manifest(root) if m["kind"] == "backgrounds")
    rng = random.Random(42)
    size = 48
    frames = {"empty": [], "non_target": [], "pest": []}
    for _ in range(24):
        with Image.open(rng.choice(bgs)) as bg:
            img, _, _ = frame(bg, None, size, rng)
        frames["empty"].append(img)
    for label, paths in by_class.items():
        if ROLE[label] == "none":
            continue
        bucket = "pest" if ROLE[label] == "pest" else "non_target"
        for p in paths[:4]:
            with Image.open(p) as ins, Image.open(rng.choice(bgs)) as bg:
                img, truth, _ = frame(bg, ins, size, rng)
            frames[bucket].append(img)
    peak = {}
    for kind, imgs in frames.items():
        peaks = []
        for img in imgs:
            dets, _ = run_frame(img, clf, fire_threshold=1.1)  # nothing fires
            peaks.append(max((d.pest_prob for d in dets), default=0.0))
        peak[kind] = peaks
        print(kind, "n=", len(peaks), "median peak pest_prob=", round(sorted(peaks)[len(peaks)//2], 3), flush=True)
    rows = []
    for t in THRESHOLDS:
        row = {"threshold": t}
        for kind, peaks in peak.items():
            row[f"fire_rate_{kind}"] = sum(p >= t for p in peaks) / len(peaks)
        rows.append(row)
        print(row, flush=True)
    out = {"patch_px": size, "n": {k: len(v) for k, v in peak.items()}, "rows": rows,
           "peak_pest_prob": peak}
    (root / "results" / "safety.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
