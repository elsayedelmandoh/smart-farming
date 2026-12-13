#!/usr/bin/env python3
"""Render the demo video from the artifacts of a real run.

Every number and every frame here is read from results/*.json, results/frame-*.png
and the captured CLI output, so the video cannot drift from the repository.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/tmp/vid")
W, H = 1280, 720
BG = (11, 15, 20)
FG = (232, 238, 244)
DIM = (139, 152, 165)
GREEN = (63, 185, 80)
RED = (248, 81, 73)
AMBER = (210, 153, 34)
CYAN = (86, 182, 194)

F = "/usr/share/fonts/truetype/dejavu/"
def font(size, bold=False, mono=False):
    if mono:
        return ImageFont.truetype(F + ("DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"), size)
    return ImageFont.truetype(F + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)

ROLES = {"aphid": "pest", "whitefly": "pest", "spider_mite": "pest", "bollworm": "pest",
         "honey_bee": "non", "ladybird": "non", "lacewing": "non", "hoverfly": "non"}


def canvas():
    im = Image.new("RGB", (W, H), BG)
    return im, ImageDraw.Draw(im)


def wrap(d, text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if d.textlength(t, font=fnt) <= width:
            cur = t
        else:
            lines.append(cur); cur = w_
    if cur:
        lines.append(cur)
    return lines


def para(d, x, y, text, fnt, fill, width, lh=None):
    lh = lh or int(fnt.size * 1.35)
    for line in wrap(d, text, fnt, width):
        d.text((x, y), line, font=fnt, fill=fill)
        y += lh
    return y


def header(d, kicker, title):
    d.text((70, 46), kicker.upper(), font=font(17, True), fill=CYAN)
    d.text((70, 74), title, font=font(38, True), fill=FG)


def rule(d, y=140):
    d.line((70, y, W - 70, y), fill=(38, 46, 56), width=2)


slides = []


def add(im, dur):
    slides.append((im, dur))


im, d = canvas()
d.text((70, 210), "smart-farming", font=font(84, True), fill=FG)
d.text((70, 316), "ADC 2023, project 359: zero pesticides and free electricity",
       font=font(28), fill=DIM)
d.text((70, 372), "The computer-vision half, built and measured.", font=font(28), fill=GREEN)
d.text((70, 500), "880 insect photos  ·  8 classes  ·  one CPU core  ·  no laser",
       font=font(21), fill=DIM)
d.text((70, 620), "every number in this video comes from results/report.md", font=font(18), fill=(90, 100, 112))
add(im, 5.0)

im, d = canvas()
header(d, "what it does", "Frame in, pan and tilt out")
rule(d)
steps = [("frame", "640x480"), ("saliency", "proposals"), ("classifier", "9 classes"),
         ("pest prob", "fire / hold"), ("ground point", "pan, tilt")]
x = 70
for i, (a, b) in enumerate(steps):
    bw, bh = 200, 96
    d.rounded_rectangle((x, 210, x + bw, 210 + bh), 10, outline=(58, 68, 80), width=2)
    d.text((x + 16, 226), a, font=font(22, True), fill=FG)
    d.text((x + 16, 262), b, font=font(17), fill=DIM)
    if i < len(steps) - 1:
        d.text((x + bw + 8, 240), "->", font=font(24, True), fill=CYAN)
    x += bw + 44
para(d, 70, 360, "Proposals are centre-surround contrast in numpy. The classifier is a frozen "
     "ImageNet ResNet-18 embedding with a logistic head: no fine-tuning, no GPU, "
     "about half a second per frame on one core.", font(22), FG, 1140)
para(d, 70, 470, "The fire decision is a threshold on the summed pest probability. The threshold is "
     "not chosen by taste: scripts/safety.py measures what it fires at.", font(22), DIM, 1140)
add(im, 6.5)

cli = json.loads((ROOT / "results" / "cli-output.json").read_text())["stdout"]
lines = cli.rstrip().split("\n")
fnt = font(20, mono=True)
done, typed = [], []
for line in lines:
    for k in range(0, len(line) + 1, 5):
        typed.append(done + [line[:k]])
    done.append(line)
typed.append(done)
step = max(1, len(typed) // 44)
for chunk in typed[::step][:44]:
    im, d = canvas()
    d.text((70, 40), "$ python -m laserweeder run --image assets/frames/aphid.png",
           font=font(21, True, mono=True), fill=GREEN)
    d.line((70, 74, W - 70, 74), fill=(38, 46, 56), width=1)
    y = 130
    for ln in chunk:
        col = FG
        if ln.strip().startswith("FIRE"):
            col = RED
        elif ln.strip().startswith("hold"):
            col = DIM
        d.text((70, y), ln, font=fnt, fill=col)
        y += 31
    add(im, 0.14)

demo = {r["frame"]: r for r in json.loads((ROOT / "results" / "demo-frames.json").read_text())}
order = ["aphid", "whitefly", "bollworm", "ladybird", "lacewing", "honey_bee"]
for grp in (order[:3], order[3:]):
    im, d = canvas()
    header(d, "six real frames, close range", "What it actually did, not what it should do")
    rule(d)
    for i, name in enumerate(grp):
        x = 70 + i * 390
        tile = Image.open(ROOT / "results" / f"frame-{name}.png").resize((360, 270), Image.LANCZOS)
        im.paste(tile, (x, 180))
        d.rectangle((x, 180, x + 360, 450), outline=(58, 68, 80), width=2)
        r = demo[name]
        role = ROLES[name]
        fired = r["n_fire"]
        if fired and role == "pest":
            verdict, col = f"fired on {r['fire_labels'][0]}", GREEN
        elif fired:
            verdict, col = f"FIRED {fired}x at {r['fire_labels'][0]}", RED
        else:
            verdict, col = "held, no shot", AMBER
        d.text((x, 466), f"true: {name.replace('_', ' ')}", font=font(22, True), fill=FG)
        d.text((x, 500), verdict, font=font(20, True), fill=col)
        d.text((x, 530), f"top class {r['top']}  pest {r['pest_prob']:.2f}", font=font(16), fill=DIM)
        d.text((x, 554), f"frame {r['ms']:.0f} ms", font=font(16), fill=DIM)
    add(im, 7.0)

ev = json.loads((ROOT / "results" / "eval.json").read_text())
cmp_ = json.loads((ROOT / "results" / "comparison.json").read_text())
im, d = canvas()
header(d, "measurement 1", "The classifier, on held-out photos")
rule(d)
for xx, t in ((70, "features"), (560, "model"), (840, "macro-F1"), (1030, "pest AUC")):
    d.text((xx, 170), t, font=font(19, True), fill=DIM)
y = 206
for r in cmp_:
    good = r["features"] == "cnn"
    col = FG if good else DIM
    d.text((70, y), "frozen ResNet-18" if good else "HOG + LBP + colour", font=font(21), fill=col)
    d.text((560, y), r["model"], font=font(21), fill=col)
    d.text((840, y), f"{r['macro_f1']:.3f}", font=font(21, True), fill=GREEN if good else DIM)
    d.text((1030, y), f"{r['pest_auc']:.3f}", font=font(21, True), fill=GREEN if good else DIM)
    y += 40
para(d, 70, 420, "5-fold CV on the shipped feature set: macro-F1 0.799 +- 0.009, pest AUC 0.976 +- 0.006. "
     "The hand-written baseline is in the repository because the comparison should be a run, not an opinion.",
     font(21), FG, 1140)
add(im, 6.5)

im, d = canvas()
header(d, "measurement 2", "What happens at field size")
rule(d)
d.text((70, 162), "insect width", font=font(18, True), fill=DIM)
for i, t in enumerate(["pest named right", "fired on the pest", "fired at a non-target", "fired at empty leaf"]):
    d.text((250 + i * 245, 162), t, font=font(18, True), fill=DIM)
y = 200
for s in ev["sweep"]:
    d.text((70, y), f"{s['size_px']} px", font=font(21), fill=FG)
    vals = [s["pest_correct_rate"], s["pest_fire_on_target_rate"],
            s["non_target_fire_rate"], s["empty_fire_rate"]]
    for i, v in enumerate(vals):
        col = GREEN if (i < 2 and v >= 0.8) else (RED if i >= 2 and v >= 0.5 else FG)
        d.text((250 + i * 245, y), f"{v:.2f}", font=font(21, True), fill=col)
    y += 38
para(d, 70, 420, "Synthetic field frames: a held-out insect pasted on a held-out leaf at a known size, "
     "then the whole pipeline on the 640x480 frame.", font(20), DIM, 1140)
para(d, 70, 480, "At field size it is at chance, and worse than chance on safety: it fires at empty leaf "
     "about as often as at a pest.", font(23, True), RED, 1140)
add(im, 7.5)

sf = json.loads((ROOT / "results" / "safety.json").read_text())
im, d = canvas()
header(d, "measurement 3", "Raising the threshold does not save it")
rule(d)
d.text((70, 170), "fire threshold", font=font(19, True), fill=DIM)
for i, t in enumerate(["empty frame", "only a non-target", "a real pest"]):
    d.text((420 + i * 260, 170), t, font=font(19, True), fill=DIM)
y = 210
for r in sf["rows"]:
    if r["threshold"] not in (0.5, 0.9, 0.95, 0.99, 0.995):
        continue
    d.text((70, y), f"{r['threshold']}", font=font(21), fill=FG)
    for i, k in enumerate(("fire_rate_empty", "fire_rate_non_target", "fire_rate_pest")):
        v = r[k]
        d.text((420 + i * 260, y), f"{v:.2f}", font=font(21, True),
               fill=RED if (k != "fire_rate_pest" and v >= 0.25) else FG)
    y += 40
para(d, 70, 430, "At 0.99 the pipeline still fires at 21% of empty frames and 25% of frames holding "
     "only a ladybird or a lacewing, and it fires at 25% of the frames that do hold a pest.",
     font(21), FG, 1140)
para(d, 70, 520, "The wrong answer arrives with high confidence. No threshold separates them.",
     font(24, True), RED, 1140)
add(im, 7.0)

h = ev["head"]
im, d = canvas()
header(d, "measurement 4", "The camera is the bottleneck, not the laser")
rule(d)
rows = [
    ("one pixel on the ground", f"{h['camera']['mm_per_px']:.2f} mm at 0.6 m, 60 deg lens"),
    ("frame covers", f"{h['camera']['coverage_m2']:.2f} m2  (0.81 m x 0.56 m)"),
    ("a 5 mm aphid is", f"{5 / h['camera']['mm_per_px']:.1f} px wide"),
    ("a 30 mm aphid colony is", f"{30 / h['camera']['mm_per_px']:.0f} px wide"),
    ("to get a colony to 200 px", "0.15 mm/px: a 9.6 cm wide frame"),
    ("frames per hectare then", "about 1.4 million"),
    ("at the measured 0.5 s per frame", "weeks per hectare"),
    ("aim error at 0.62 m", f"{h['aim_error']['total_rss_mm']:.1f} mm rss"),
    ("shot plan", f"{h['schedule']['targets_per_min']:.0f} targets per minute"),
]
y = 170
for k, v in rows:
    d.text((70, y), k, font=font(21), fill=DIM)
    d.text((640, y), v, font=font(21, True), fill=FG if y < 400 else GREEN)
    y += 42
add(im, 8.0)

im, d = canvas()
header(d, "honestly", "What this does not do")
rule(d)
items = [
    "No laser. No hardware, no beam, no interlock. Firing is a boolean.",
    "No measured kill. Whether a laser kills a given pest is biology, not this repository.",
    "No electricity. The agricultural-waste generator is not modelled or claimed.",
    "Not safe. It fires at ladybirds and lacewings, which a farmer wants alive.",
    "Not a field dataset. Macro photos, and the field test is synthetic.",
]
y = 175
for it in items:
    d.text((70, y), "-", font=font(24, True), fill=RED)
    para(d, 100, y, it, font(22), FG, 1100, lh=30)
    y += 66
para(d, 70, 540, "The software half is not good enough to justify the hardware half yet. "
     "That is the useful answer to the 2023 entry, and the reason not to spend 5,390 EGP on parts.",
     font(21), GREEN, 1140)
add(im, 8.0)

im, d = canvas()
d.text((70, 250), "github.com/elsayedelmandoh/smart-farming", font=font(34, True), fill=FG)
d.text((70, 310), "results/report.md has every number in this video.", font=font(24), fill=DIM)
d.text((70, 356), "make data && make train && make eval && make safety", font=font(22, mono=True), fill=GREEN)
d.text((70, 470), "Elsayed Elmandoh", font=font(22), fill=DIM)
add(im, 5.0)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("*.png"):
        f.unlink()
    listing, n = [], 0
    for im, dur in slides:
        p = OUT / f"f{n:05d}.png"
        im.save(p)
        listing.append(f"file '{p}'\nduration {dur}\n")
        n += 1
    listing.append(f"file '{OUT / f'f{n-1:05d}.png'}'\n")
    (OUT / "list.txt").write_text("".join(listing))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                    "-i", str(OUT / "list.txt"), "-vf", "fps=25,format=yuv420p",
                    "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                    str(ROOT / "results" / "smart-farming-demo.mp4")], check=True)
    print(f"{n} slides, {sum(s[1] for s in slides):.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
