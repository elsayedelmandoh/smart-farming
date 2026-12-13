#!/usr/bin/env python3
"""Measure what the pipeline actually does.

Three measurements, all on held-out photos:
  1. classification: macro-F1, per class, pest AUC, risk-coverage;
  2. field frames at different insect sizes: can it find the pest, how far off
     is the aim, and how often does it fire at something that is not a pest;
  3. the head: aim error budget, reach, and shot throughput.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from laserweeder.composites import frame  # noqa: E402
from laserweeder.controller import ServoSpec, out_of_reach, plan  # noqa: E402
from laserweeder.detect import run_frame  # noqa: E402
from laserweeder.geometry import Camera, LaserHead, aim_error_mm, min_resolution_for_error  # noqa: E402
from laserweeder.model import compare, load_manifest, train_final  # noqa: E402
from laserweeder.taxa import ROLE  # noqa: E402

FIRE_T = 0.90
SCALES = [24, 32, 48, 64, 96]
PER_CLASS = 3
EMPTY_PER_SCALE = 6


def median(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default="results/eval.json")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out_path = root / a.out
    out_path.parent.mkdir(exist_ok=True)
    results: dict = {"fire_threshold": FIRE_T, "scales": SCALES}

    t0 = time.perf_counter()
    fit = train_final(root)
    clf = fit["clf"]
    results["classification"] = fit["report"]
    print(f"trained in {time.perf_counter() - t0:.1f}s: macroF1={fit['report']['test_macro_f1']:.3f} "
          f"auc={fit['report']['pest_auc']:.3f}", flush=True)

    if not (root / "results" / "comparison.json").exists():
        results["comparison"] = compare(root)
        (root / "results" / "comparison.json").write_text(json.dumps(results["comparison"], indent=1))

    by_class: dict[str, list[str]] = {}
    for p, y in zip(fit["paths_test"], fit["y_test"]):
        by_class.setdefault(y, []).append(str(root / p))
    bgs = sorted(str(root / m["path"]) for m in load_manifest(root) if m["kind"] == "backgrounds")

    cam = Camera()
    mm_px = cam.mm_per_px()
    sweep = []
    for si, scale in enumerate(SCALES):
        rng = random.Random(1000 + si)
        rows = []
        for label, paths in sorted(by_class.items()):
            for p in paths[:PER_CLASS]:
                with Image.open(p) as ins, Image.open(rng.choice(bgs)) as bg:
                    img, truth, _ = frame(bg, ins, scale, rng)
                dets, timing = run_frame(img, clf, fire_threshold=FIRE_T)
                tx, ty = truth
                dists = [math.hypot(d.centre[0] - tx, d.centre[1] - ty) for d in dets]
                best = int(np.argmin(dists)) if dists else None
                near = [d for d, dist in zip(dets, dists) if dist <= max(24, scale * 0.75)]
                fired = [d for d in near if d.pest_prob >= FIRE_T]
                rows.append({
                    "label": label, "role": ROLE[label],
                    "best_label": dets[best].label if best is not None else None,
                    "best_dist_px": dists[best] if best is not None else None,
                    "correct": bool(best is not None and dets[best].label == label
                                    and dists[best] <= max(24, scale * 0.75)),
                    "fired_on_target": bool(fired),
                    "any_fire": any(d.pest_prob >= FIRE_T for d in dets),
                    "total_ms": timing["total_ms"],
                })
        empty_fires = 0
        for k in range(EMPTY_PER_SCALE):
            with Image.open(rng.choice(bgs)) as bg:
                img, _, _ = frame(bg, None, scale, rng)
            dets, _ = run_frame(img, clf, fire_threshold=FIRE_T)
            empty_fires += int(any(d.pest_prob >= FIRE_T for d in dets))
        pests = [r for r in rows if r["role"] == "pest"]
        non = [r for r in rows if r["role"] == "non_target"]
        entry = {
            "size_px": scale,
            "n_pest": len(pests), "n_non_target": len(non),
            "pest_correct_rate": float(np.mean([r["correct"] for r in pests])),
            "pest_fire_on_target_rate": float(np.mean([r["fired_on_target"] for r in pests])),
            "non_target_fire_rate": float(np.mean([r["any_fire"] for r in non])),
            "empty_fire_rate": empty_fires / EMPTY_PER_SCALE,
            "median_aim_error_px": median([r["best_dist_px"] for r in rows]),
            "median_aim_error_mm": (median([r["best_dist_px"] for r in rows]) or 0) * mm_px,
            "median_frame_ms": median([r["total_ms"] for r in rows]),
        }
        sweep.append(entry)
        print(entry, flush=True)
        results["sweep"] = sweep
        out_path.write_text(json.dumps(results, indent=1))

    err = aim_error_mm(cam, servo_resolution_deg=ServoSpec().resolution_deg,
                       px_error=2.0, range_m=math.sqrt(cam.height_m ** 2 + 0.16 ** 2))
    targets = [(i, *LaserHead().aim(cam, 100 + 55 * i, 90 + 60 * (i % 5))[:2]) for i in range(12)]
    shots, stats = plan(targets, ServoSpec(), dwell_s=0.15)
    results["head"] = {
        "camera": {"width_px": cam.width_px, "height_px": cam.height_px,
                   "hfov_deg": cam.hfov_deg, "height_m": cam.height_m,
                   "tilt_deg": cam.tilt_deg, "mm_per_px": mm_px,
                   "footprint_m": cam.footprint_m(), "coverage_m2": cam.coverage_m2()},
        "aim_error": err,
        "resolution_for_1mm": min_resolution_for_error(cam, 1.0),
        "resolution_for_2mm": min_resolution_for_error(cam, 2.0),
        "reach": {"n_targets": len(targets), "out_of_reach": out_of_reach(targets)},
        "schedule": stats,
        "spot_radius_mm": LaserHead().spot_mm(cam, cam.width_px / 2, cam.height_px / 2),
    }
    out_path.write_text(json.dumps(results, indent=1))
    print(json.dumps(results["head"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
