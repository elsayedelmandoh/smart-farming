"""Gradio app: upload a frame, see what the head would do with it.

Same pipeline as the CLI and the evaluation: proposals, classifier, fire
decision, camera geometry, shot plan. Nothing here is a mock-up, and nothing
here fires anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
from PIL import Image

from .cli import draw
from .controller import ServoSpec, out_of_reach, plan
from .detect import run_frame
from .geometry import Camera, LaserHead

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "pest_clf.joblib"
NOTE = ("Simulation only. There is no laser, no beam and no interlock behind this. "
        "The measurements in results/report.md are why.")

_clf = None


def classifier():
    global _clf
    if _clf is None:
        if not MODEL.exists():
            raise gr.Error("No model at models/pest_clf.joblib. Run `make train` first.")
        _clf = joblib.load(MODEL)
    return _clf


def analyse(image, threshold, camera_height, hfov):
    if image is None:
        raise gr.Error("Upload an image first.")
    img = Image.fromarray(image).convert("RGB") if isinstance(image, np.ndarray) else image.convert("RGB")
    cam = Camera(height_m=float(camera_height), hfov_deg=float(hfov))
    clf = classifier()
    dets, timing = run_frame(img, clf, fire_threshold=float(threshold))
    annotated = draw(img, dets, cam, {})

    if not dets:
        return (annotated, {}, "**No proposal.** Nothing in this frame looks like an insect, so there is no shot.",
                "", "")

    top = dets[0]
    proba = clf.predict_proba(_embed([img.crop(top.box)]))[0]
    labels = {c: float(p) for c, p in zip(clf.classes_, proba)}
    labels = dict(sorted(labels.items(), key=lambda kv: -kv[1]))

    fired = [d for d in dets if d.fire]
    if fired:
        decision = (f"### FIRE\n**{top.label}**, pest probability **{top.pest_prob:.2f}** "
                    f"(threshold {float(threshold):.2f}).\n\n{len(fired)} shot(s) in this frame.")
    else:
        decision = (f"### HOLD\nBest candidate is **{top.label}** with pest probability "
                    f"**{top.pest_prob:.2f}**, below the {float(threshold):.2f} threshold. No shot.")

    targets = []
    rows = []
    for i, d in enumerate(dets):
        if not d.fire:
            continue
        pan, tilt, rng, spot = LaserHead().aim(cam, *d.centre)
        d.pan_deg, d.tilt_deg = pan, tilt
        targets.append((i, pan, tilt))
        rows.append(f"| {d.label} | {pan:+.1f} | {tilt:.1f} | {rng:.3f} | {spot * 2:.1f} |")
    unreachable = set(out_of_reach(targets))
    if rows:
        angles = ("| target | pan deg | tilt deg | range m | spot mm |\n| --- | --- | --- | --- | --- |\n"
                  + "\n".join(rows))
        if unreachable:
            angles += f"\n\n{len(unreachable)} target(s) outside the servo limits."
    else:
        angles = "No angles: nothing passed the threshold."

    shots, stats = plan(targets, ServoSpec(), dwell_s=0.15)
    if stats["n_targets"]:
        schedule = (f"**{stats['n_targets']} targets, {stats['total_s']:.2f} s, "
                    f"{stats['targets_per_min']:.0f} targets per minute**\n\n"
                    f"mean slew {stats['mean_slew_s'] * 1000:.0f} ms, "
                    f"dwell {stats['dwell_s'] * 1000:.0f} ms, "
                    f"settle {stats['settle_s'] * 1000:.0f} ms")
    else:
        schedule = "No shot plan: nothing to aim at."
    schedule += (f"\n\nframe {timing['total_ms']:.0f} ms "
                 f"({timing['n_proposals']} proposals, {timing['propose_ms']:.0f} ms to propose, "
                 f"{timing['classify_ms']:.0f} ms to classify) at {cam.mm_per_px():.2f} mm/px, "
                 f"covering {cam.coverage_m2():.2f} m2")
    return annotated, labels, decision, angles, schedule


def _embed(crops):
    from .deep import embed
    return embed(crops, size=224)


def build():
    examples = sorted(str(p) for p in (ROOT / "assets" / "frames").glob("*.png"))
    with gr.Blocks(title="laser weeder") as demo:
        gr.Markdown("# Laser weeder\nOne frame in, the pan and tilt out. "
                    "Computer-vision half of ADC 2023 project 359, built and measured.\n\n"
                    f"<sub>{NOTE}</sub>")
        with gr.Row():
            with gr.Column(scale=5):
                image = gr.Image(label="Frame", type="numpy", height=360)
                threshold = gr.Slider(0.5, 0.999, value=0.90, step=0.005,
                                      label="Fire threshold on pest probability")
                with gr.Row():
                    height = gr.Slider(0.2, 1.2, value=0.60, step=0.01, label="Camera height (m)")
                    hfov = gr.Slider(20, 90, value=60, step=1, label="Horizontal FOV (deg)")
                run = gr.Button("Analyse frame", variant="primary")
                if examples:
                    gr.Examples(examples=examples, inputs=image, label="Frames from the dataset")
            with gr.Column(scale=7):
                out_img = gr.Image(label="What it would aim at", height=360)
                decision = gr.Markdown()
                probs = gr.Label(label="Class probabilities for the best candidate", num_top_classes=5)
                angles = gr.Markdown()
                schedule = gr.Markdown()
        run.click(analyse, [image, threshold, height, hfov],
                  [out_img, probs, decision, angles, schedule])
        image.change(analyse, [image, threshold, height, hfov],
                     [out_img, probs, decision, angles, schedule])
    return demo


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    build().launch(server_name=a.host, server_port=a.port, share=False, quiet=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
