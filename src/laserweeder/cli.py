"""Command line: look at one frame and say what the head would do about it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
from PIL import Image, ImageDraw

from .controller import ServoSpec, out_of_reach, plan
from .detect import run_frame
from .geometry import Camera, LaserHead

ROOT = Path(__file__).resolve().parents[2]


def draw(img: Image.Image, dets, cam: Camera, shots_by_id: dict) -> Image.Image:
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for i, det in enumerate(dets):
        colour = (220, 30, 30) if det.fire else (240, 200, 40)
        d.rectangle(det.box, outline=colour, width=2)
        tag = f"{det.label} {det.class_prob:.2f} pest={det.pest_prob:.2f}"
        d.text((det.box[0] + 2, max(0, det.box[1] - 11)), tag, fill=colour)
        if det.fire:
            cx, cy = det.centre
            pan, tilt, rng, spot = LaserHead().aim(cam, cx, cy)
            r_px = max(3, spot / cam.mm_per_px())
            d.ellipse((cx - r_px, cy - r_px, cx + r_px, cy + r_px), outline=(255, 60, 60), width=2)
            d.line((cx - 8, cy, cx + 8, cy), fill=(255, 60, 60))
            d.line((cx, cy - 8, cx, cy + 8), fill=(255, 60, 60))
            d.text((cx + 6, cy + 4), f"{pan:+.1f}/{tilt:.1f}", fill=(255, 120, 120))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="laserweeder", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="classify one frame and plan the shots")
    run.add_argument("--image", required=True)
    run.add_argument("--model", default="models/pest_clf.joblib")
    run.add_argument("--threshold", type=float, default=0.90)
    run.add_argument("--out", default=None, help="write an annotated PNG here")
    run.add_argument("--camera-height", type=float, default=0.60)
    run.add_argument("--hfov", type=float, default=60.0)
    run.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    clf = joblib.load(Path(a.model) if Path(a.model).exists() else ROOT / a.model)
    img = Image.open(a.image)
    cam = Camera(height_m=a.camera_height, hfov_deg=a.hfov)
    dets, timing = run_frame(img, clf, fire_threshold=a.threshold)
    targets = []
    for i, det in enumerate(dets):
        if not det.fire:
            continue
        pan, tilt, rng, spot = LaserHead().aim(cam, *det.centre)
        det.pan_deg, det.tilt_deg = pan, tilt
        det.aim_error_mm = abs(pan) and spot
        targets.append((i, pan, tilt))
    shots, stats = plan(targets, ServoSpec(), dwell_s=0.15)
    unreachable = set(out_of_reach(targets))

    report = {
        "image": a.image,
        "camera": {"height_m": cam.height_m, "hfov_deg": cam.hfov_deg,
                   "mm_per_px": round(cam.mm_per_px(), 3),
                   "coverage_m2": round(cam.coverage_m2(), 3)},
        "timing": {k: round(v, 1) for k, v in timing.items()},
        "detections": [
            {"box": d.box, "label": d.label, "class_prob": round(d.class_prob, 4),
             "pest_prob": round(d.pest_prob, 4), "fire": d.fire,
             "pan_deg": None if d.pan_deg is None else round(d.pan_deg, 2),
             "tilt_deg": None if d.tilt_deg is None else round(d.tilt_deg, 2),
             "out_of_reach": i in unreachable}
            for i, d in enumerate(dets)
        ],
        "schedule": stats,
    }
    if a.out:
        draw(img, dets, cam, {}).save(a.out)
    if a.json:
        print(json.dumps(report, indent=1))
        return 0

    print(f"frame {img.width}x{img.height}  camera {cam.height_m:.2f} m, "
          f"{cam.hfov_deg:.0f} deg FOV, {cam.mm_per_px():.2f} mm/px, "
          f"covers {cam.coverage_m2():.3f} m2")
    print(f"proposals {timing['n_proposals']} in {timing['propose_ms']:.0f} ms, "
          f"classified in {timing['classify_ms']:.0f} ms, frame total {timing['total_ms']:.0f} ms")
    if not dets:
        print("nothing proposed: no shot")
        return 0
    for i, d in enumerate(dets):
        state = "FIRE" if d.fire else "hold"
        extra = ""
        if d.fire:
            extra = f"  pan {d.pan_deg:+.1f} deg  tilt {d.tilt_deg:.1f} deg"
            if i in unreachable:
                extra += "  OUT OF REACH"
        print(f"  {state}  {d.label:12s} class={d.class_prob:.2f} pest={d.pest_prob:.2f}"
              f"  box={d.box}{extra}")
    if stats["n_targets"]:
        print(f"shot plan: {stats['n_targets']} targets, {stats['total_s']:.2f} s, "
              f"{stats['targets_per_min']:.0f} targets/min, mean slew {stats['mean_slew_s']*1000:.0f} ms, "
              f"dwell {stats['dwell_s']*1000:.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
