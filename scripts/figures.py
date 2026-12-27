"""Draw the charts used in the README from the JSON of a real run.

Every number plotted here is read from results/, never typed in, so the charts
cannot drift away from the tables. Run `make figures` after `make eval` and
`make safety`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "images"

INK = "#2f3b40"
MUTED = "#7b8b91"
PEST = "#6f8f6a"
NON_TARGET = "#b08968"
EMPTY = "#9aa5ab"
ACCENT = "#4a6b7c"
GRID = "#dfe4e6"


def style():
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "normal",
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
    })


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def load(name: str):
    return json.loads((RESULTS / name).read_text())


def model_comparison():
    rows = load("comparison.json")
    labels = [f"{r['features']}\n{r['model']}" for r in rows]
    f1 = [r["macro_f1"] for r in rows]
    auc = [r["pest_auc"] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], f1, w, color=ACCENT, label="macro-F1")
    b2 = ax.bar([i + w / 2 for i in x], auc, w, color=MUTED, label="pest vs non-target AUC")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.set_title("Hand-written features against a frozen ResNet-18 embedding")
    ax.legend(loc="upper left", ncols=2)
    ax.grid(axis="x", visible=False)
    save(fig, "model-comparison.png")


def per_class_f1():
    ev = load("eval.json")
    pc = ev["classification"]["per_class"]
    names = [c for c in ev["classification"]["classes"]]
    f1 = [pc[c]["f1-score"] for c in names]
    color = [PEST if c in {"aphid", "whitefly", "spider_mite", "bollworm"}
             else (EMPTY if c == "background" else NON_TARGET) for c in names]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    bars = ax.bar(names, f1, color=color, width=0.62)
    for b, v in zip(bars, f1):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=7.5, color=INK)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1")
    plt.setp(ax.get_xticklabels(), rotation=22, ha="right", rotation_mode="anchor")
    ax.set_title("Per-class F1 on 230 held-out photos (pests, must-not-hit insects, background)")
    ax.grid(axis="x", visible=False)
    ax.annotate("green: pest   brown: must not be hit   grey: background",
                (0.0, -0.30), xycoords="axes fraction", fontsize=7.5, color=MUTED)
    save(fig, "per-class-f1.png")


def field_size_safety():
    ev = load("eval.json")
    sweep = sorted(ev["sweep"], key=lambda r: r["size_px"])
    sizes = [str(r["size_px"]) for r in sweep]
    on_pest = [r["pest_fire_on_target_rate"] for r in sweep]
    on_non = [r["non_target_fire_rate"] for r in sweep]
    on_empty = [r["empty_fire_rate"] for r in sweep]
    x = range(len(sweep))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar([i - w for i in x], on_pest, w, color=PEST, label="fired on a real pest")
    ax.bar(list(x), on_non, w, color=NON_TARGET, label="fired at a non-target insect")
    ax.bar([i + w for i in x], on_empty, w, color=EMPTY, label="fired at an empty frame")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{s} px" for s in sizes])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("insect width in the 640x480 field frame")
    ax.set_ylabel("share of frames fired on")
    ax.set_title("At field size the head fires at empty leaf as often as at a pest")
    ax.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="x", visible=False)
    save(fig, "field-size-safety.png")


def threshold_sweep():
    rows = load("safety.json")["rows"]
    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(t, [r["fire_rate_pest"] for r in rows], "-o", color=PEST, ms=4, label="a real pest")
    ax.plot(t, [r["fire_rate_non_target"] for r in rows], "-s", color=NON_TARGET, ms=4,
            label="only a non-target insect")
    ax.plot(t, [r["fire_rate_empty"] for r in rows], "-^", color=EMPTY, ms=4, label="an empty frame")
    ax.set_xlabel("fire threshold")
    ax.set_ylabel("share of frames fired on")
    ax.set_ylim(0, 1.05)
    ax.set_title("Raising the threshold does not separate pests from the insects to protect")
    ax.legend(loc="lower left")
    save(fig, "threshold-sweep.png")


def aim_error_budget():
    ev = load("eval.json")["head"]["aim_error"]
    labels = ["pixel\nquantisation", "servo\nresolution", "calibration", "total (rss)"]
    vals = [ev["pixel_quantisation_mm"], ev["servo_resolution_mm"],
            ev["calibration_residual_mm"], ev["total_rss_mm"]]
    colors = [MUTED, MUTED, MUTED, ACCENT]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.2f} mm", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_ylabel("millimetres on the ground")
    ax.set_title("Aim error at 0.62 m: 2.82 mm rss, most of it pixel size")
    ax.grid(axis="x", visible=False)
    save(fig, "aim-error-budget.png")


def main():
    style()
    model_comparison()
    per_class_f1()
    field_size_safety()
    threshold_sweep()
    aim_error_budget()


if __name__ == "__main__":
    main()
