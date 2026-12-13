#!/usr/bin/env python3
"""Render the short demo video: the Gradio app, then the numbers behind it.

The app frames are screenshots taken by scripts/shoot_app.py from a real
headless Chrome against the running app. The numbers are read from results/*.json.
Nothing here is drawn by hand except the captions.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SHOTS = Path("/tmp/appshots")
OUT = Path("/tmp/vidapp")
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
    d.text((70, 34), kicker.upper(), font=font(16, True), fill=CYAN)
    d.text((70, 60), title, font=font(34, True), fill=FG)
    d.line((70, 118, W - 70, 118), fill=(38, 46, 56), width=2)


slides = []
def add(im, dur):
    slides.append((im, dur))


def app_shot(name, caption):
    im = Image.new("RGB", (W, H), BG)
    src = Image.open(SHOTS / name).convert("RGB").resize((1280, 800), Image.LANCZOS)
    im.paste(src.crop((0, 0, 1280, 720)), (0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((0, H - 44, W, H), fill=(8, 11, 15))
    d.text((70, H - 33), caption, font=font(19, True), fill=GREEN)
    return im


# 1 title
im, d = canvas()
d.text((70, 220), "smart-farming", font=font(80, True), fill=FG)
d.text((70, 320), "ADC 2023, project 359: zero pesticides and free electricity",
       font=font(26), fill=DIM)
d.text((70, 372), "The computer-vision half, as an app you can run.", font=font(26), fill=GREEN)
d.text((70, 500), "python -m laserweeder.app", font=font(24, mono=True), fill=CYAN)
add(im, 3.0)

# 2 app: upload + result
add(app_shot("01-aphid.png", "the app, running locally: upload a frame"), 4.5)
# 3 app: angles and shot plan
add(app_shot("07-angles.png", "same frame: pan, tilt, spot, shot plan"), 4.5)

# 4 six-frame verdict strip
demo = {r["frame"]: r for r in json.loads((ROOT / "results" / "demo-frames.json").read_text())}
order = ["aphid", "whitefly", "bollworm", "ladybird", "lacewing", "honey_bee"]
im, d = canvas()
header(d, "six real frames through the app", "Three right, two wrong, one held")
for i, name in enumerate(order):
    x = 70 + (i % 3) * 390
    y = 150 + (i // 3) * 280
    tile = Image.open(ROOT / "results" / f"frame-{name}.png").resize((240, 180), Image.LANCZOS)
    im.paste(tile, (x, y))
    d.rectangle((x, y, x + 240, y + 180), outline=(58, 68, 80), width=2)
    r = demo[name]
    fired = r["n_fire"]
    if fired and name in ("aphid", "whitefly", "bollworm"):
        head, at, col = "fired", r["fire_labels"][0], GREEN
    elif fired:
        head, at, col = f"FIRED {fired}x", f"at {r['fire_labels'][0]}", RED
    else:
        head, at, col = "held", "no shot", AMBER
    d.text((x + 254, y + 18), name.replace("_", " "), font=font(22, True), fill=FG)
    d.text((x + 254, y + 52), head, font=font(18, True), fill=col)
    d.text((x + 254, y + 78), at, font=font(16), fill=col)
    d.text((x + 254, y + 104), f"pest {r['pest_prob']:.2f}", font=font(15), fill=DIM)
add(im, 6.0)

# 5 classifier
ev = json.loads((ROOT / "results" / "eval.json").read_text())
cmp_ = json.loads((ROOT / "results" / "comparison.json").read_text())
im, d = canvas()
header(d, "measurement 1", "The classifier, held-out photos")
for xx, t in ((70, "features"), (560, "model"), (840, "macro-F1"), (1030, "pest AUC")):
    d.text((xx, 145), t, font=font(18, True), fill=DIM)
y = 180
for r in cmp_:
    good = r["features"] == "cnn"
    col = FG if good else DIM
    d.text((70, y), "frozen ResNet-18" if good else "HOG + LBP + colour", font=font(21), fill=col)
    d.text((560, y), r["model"], font=font(21), fill=col)
    d.text((840, y), f"{r['macro_f1']:.3f}", font=font(21, True), fill=GREEN if good else DIM)
    d.text((1030, y), f"{r['pest_auc']:.3f}", font=font(21, True), fill=GREEN if good else DIM)
    y += 40
para(d, 70, 400, "5-fold CV on the shipped features: macro-F1 0.799 +- 0.009, pest AUC 0.976 +- 0.006.",
     font(21), FG, 1140)
para(d, 70, 450, "The hand-written baseline is in the repository because the comparison should be a run, "
     "not an opinion.", font(19), DIM, 1140)
add(im, 4.5)

# 6 field size
im, d = canvas()
header(d, "measurement 2", "At field size it is at chance")
d.text((70, 140), "insect width", font=font(17, True), fill=DIM)
for i, t in enumerate(["pest named right", "fired on the pest", "fired at a non-target", "fired at empty leaf"]):
    d.text((250 + i * 245, 140), t, font=font(17, True), fill=DIM)
y = 178
for s in ev["sweep"]:
    d.text((70, y), f"{s['size_px']} px", font=font(21), fill=FG)
    vals = [s["pest_correct_rate"], s["pest_fire_on_target_rate"],
            s["non_target_fire_rate"], s["empty_fire_rate"]]
    for i, v in enumerate(vals):
        col = GREEN if (i < 2 and v >= 0.8) else (RED if i >= 2 and v >= 0.5 else FG)
        d.text((250 + i * 245, y), f"{v:.2f}", font=font(21, True), fill=col)
    y += 36
para(d, 70, 400, "Synthetic field frames from held-out photos, whole pipeline, 640x480.",
     font(19), DIM, 1140)
para(d, 70, 450, "It fires at empty leaf about as often as at a pest.", font(23, True), RED, 1140)
add(im, 5.0)

# 7 safety
sf = json.loads((ROOT / "results" / "safety.json").read_text())
im, d = canvas()
header(d, "measurement 3", "Raising the threshold does not save it")
d.text((70, 145), "fire threshold", font=font(18, True), fill=DIM)
for i, t in enumerate(["empty frame", "only a non-target", "a real pest"]):
    d.text((420 + i * 260, 145), t, font=font(18, True), fill=DIM)
y = 182
for r in sf["rows"]:
    if r["threshold"] not in (0.5, 0.9, 0.95, 0.99, 0.995):
        continue
    d.text((70, y), f"{r['threshold']}", font=font(21), fill=FG)
    for i, k in enumerate(("fire_rate_empty", "fire_rate_non_target", "fire_rate_pest")):
        v = r[k]
        d.text((420 + i * 260, y), f"{v:.2f}", font=font(21, True),
               fill=RED if (k != "fire_rate_pest" and v >= 0.25) else FG)
    y += 38
para(d, 70, 400, "At 0.99: 21% of empty frames, 25% of ladybird and lacewing frames, 25% of pest frames.",
     font(21), FG, 1140)
para(d, 70, 448, "The wrong answer arrives with high confidence.", font(23, True), RED, 1140)
add(im, 4.5)

# 8 optics + conclusion
h = ev["head"]
im, d = canvas()
header(d, "measurement 4", "The camera is the bottleneck, not the laser")
rows = [
    ("one pixel on the ground", f"{h['camera']['mm_per_px']:.2f} mm at 0.6 m, 60 deg lens"),
    ("a 5 mm aphid is", f"{5 / h['camera']['mm_per_px']:.1f} px wide"),
    ("to get an aphid colony to 200 px", "a 9.6 cm wide frame"),
    ("frames per hectare then", "about 1.4 million, weeks at 0.5 s per frame"),
    ("aim error at 0.62 m", f"{h['aim_error']['total_rss_mm']:.1f} mm rss"),
    ("shot plan", f"{h['schedule']['targets_per_min']:.0f} targets per minute"),
]
y = 150
for k, v in rows:
    d.text((70, y), k, font=font(21), fill=DIM)
    d.text((640, y), v, font=font(21, True), fill=FG)
    y += 42
para(d, 70, 430, "No laser, no measured kill, no electricity, and not safe: it fires at ladybirds and "
     "lacewings. The software half is not good enough to justify the hardware half yet.",
     font(22), GREEN, 1140)
add(im, 6.0)

# 9 end
im, d = canvas()
d.text((70, 270), "github.com/elsayedelmandoh/smart-farming", font=font(32, True), fill=FG)
d.text((70, 330), "results/report.md has every number in this video.", font=font(23), fill=DIM)
d.text((70, 378), "python -m laserweeder.app", font=font(22, mono=True), fill=GREEN)
add(im, 2.5)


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
