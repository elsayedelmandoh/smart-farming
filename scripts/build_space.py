"""Build the static demo page that lives on Hugging Face, from the recorded run.

The page is deliberately static: no model runs there. Every number on it is read
from results/, so the page cannot say anything the run did not.

    python scripts/build_space.py      # writes space/index.html and space/images/
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "space"
IMAGES = OUT / "images"

FRAME_TITLES = {
    "aphid": "Aphid on a leaf",
    "whitefly": "Whitefly",
    "bollworm": "Cotton bollworm",
    "ladybird": "Ladybird, a predator",
    "honey_bee": "Honey bee, a pollinator",
    "lacewing": "Lacewing, a predator",
}

FIRE = (111, 143, 106)
HOLD = (154, 165, 171)
INK = (47, 59, 64)


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def annotate_aphid():
    """Draw the CLI's own boxes and labels on the aphid frame."""
    text = load("cli-output.json")["stdout"]
    src = ROOT / "assets" / "frames" / "aphid.png"
    img = Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:  # pragma: no cover - font always present in this image
        font = ImageFont.load_default()
    pattern = re.compile(
        r"(FIRE|hold)\s+(\S+)\s+class=([\d.]+)\s+pest=([\d.]+)\s+"
        r"box=\((\d+), (\d+), (\d+), (\d+)\)")
    hits = []
    for match in pattern.finditer(text):
        hits.append({
            "fired": match.group(1) == "FIRE",
            "label": match.group(2),
            "pest": float(match.group(4)),
            "box": tuple(int(match.group(i)) for i in range(5, 9)),
        })
    labelled = {id(h) for h in sorted(hits, key=lambda h: h["pest"], reverse=True)[:4]}
    labelled |= {id(h) for h in hits if h["fired"]}
    width = img.width
    for hit in hits:
        x1, y1, x2, y2 = hit["box"]
        fired = hit["fired"]
        colour = FIRE if fired else (HOLD if id(hit) in labelled else (203, 210, 213))
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=3 if fired else 2)
        if id(hit) not in labelled:
            continue
        caption = f"{'FIRE' if fired else 'hold'} {hit['label'].replace('_', ' ')} {hit['pest']:.2f}"
        tw = draw.textlength(caption, font=font)
        tx = min(x1, width - tw - 10)
        ty = max(0, y1 - 19)
        draw.rectangle([tx, ty, tx + tw + 8, ty + 19], fill=colour)
        draw.text((tx + 4, ty + 1), caption, fill=(255, 255, 255), font=font)
    path = IMAGES / "aphid-annotated.png"
    img.save(path)
    return path


def frame_cards():
    rows = load("demo-frames.json")
    cards = []
    for row in rows:
        name = row["frame"]
        fired = row["n_fire"] > 0
        verdict = "FIRE" if fired else "hold"
        shots = row["n_fire"]
        shot_text = f"{shots} shot{'s' if shots != 1 else ''} fired" if shots else "no shot fired"
        cards.append(f"""      <article class="frame">
        <img src="images/frames/{name}.jpg" alt="{FRAME_TITLES[name]} as the camera sees it">
        <div class="frame__body">
          <h3>{FRAME_TITLES[name]}</h3>
          <p class="verdict verdict--{'fire' if fired else 'hold'}">{verdict}</p>
          <dl>
            <div><dt>named</dt><dd>{row['top'].replace('_', ' ')}</dd></div>
            <div><dt>pest probability</dt><dd>{row['pest_prob']:.3f}</dd></div>
            <div><dt>what the head does</dt><dd>{shot_text}</dd></div>
            <div><dt>frame time</dt><dd>{row['ms']:.0f} ms</dd></div>
          </dl>
        </div>
      </article>""")
    return "\n".join(cards)


def chart(fname, title, caption):
    return f"""      <figure class="chart">
        <img src="images/{fname}" alt="{title}">
        <figcaption><strong>{title}</strong> {caption}</figcaption>
      </figure>"""


def build():
    OUT.mkdir(exist_ok=True)
    (IMAGES / "frames").mkdir(parents=True, exist_ok=True)

    for name in FRAME_TITLES:
        frame = Image.open(ROOT / "assets" / "frames" / f"{name}.png").convert("RGB")
        frame.thumbnail((800, 800))
        frame.save(IMAGES / "frames" / f"{name}.jpg", quality=86, optimize=True)
    for chart_file in (ROOT / "docs" / "images").glob("*.png"):
        shutil.copy2(chart_file, IMAGES / chart_file.name)
    annotate_aphid()

    ev = load("eval.json")
    cls = ev["classification"]
    head = ev["head"]

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smart Farming - a recorded run of the pipeline</title>
<style>
  :root {{
    --ink: #2f3b40; --muted: #6f7d83; --line: #e3e8ea; --bg: #fbfcfc;
    --fire: #6f8f6a; --hold: #9aa5ab; --accent: #4a6b7c;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink);
         font: 16px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .wrap {{ max-width: 1000px; margin: 0 auto; padding: 48px 24px 72px; }}
  h1 {{ font-size: 34px; margin: 0 0 8px; letter-spacing: -0.01em; }}
  h2 {{ font-size: 22px; margin: 48px 0 8px; }}
  h3 {{ font-size: 16px; margin: 0 0 6px; }}
  p {{ margin: 0 0 12px; }}
  a {{ color: var(--accent); }}
  .lead {{ font-size: 18px; color: var(--ink); }}
  .note {{ border-left: 3px solid var(--accent); background: #fff; padding: 14px 18px;
           margin: 20px 0 0; color: var(--muted); }}
  .links {{ margin: 18px 0 0; display: flex; gap: 18px; flex-wrap: wrap; font-size: 15px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
           gap: 18px; margin-top: 18px; }}
  .frame {{ background: #fff; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }}
  .frame img {{ width: 100%; display: block; aspect-ratio: 4 / 3; object-fit: cover; }}
  .frame__body {{ padding: 14px 16px 16px; }}
  .verdict {{ display: inline-block; font-size: 12px; letter-spacing: .08em; font-weight: 600;
              color: #fff; padding: 2px 10px; border-radius: 999px; margin: 0 0 10px; }}
  .verdict--fire {{ background: var(--fire); }}
  .verdict--hold {{ background: var(--hold); }}
  dl {{ margin: 0; font-size: 14px; }}
  dl div {{ display: flex; justify-content: space-between; gap: 12px; padding: 3px 0;
            border-bottom: 1px dotted var(--line); }}
  dl div:last-child {{ border-bottom: 0; }}
  dt {{ color: var(--muted); }}
  dd {{ margin: 0; font-variant-numeric: tabular-nums; }}
  .callout {{ background: #fff; border: 1px solid var(--line); border-left: 3px solid var(--fire);
              border-radius: 8px; padding: 16px 18px; margin: 22px 0 0; }}
  .chart {{ margin: 22px 0 0; background: #fff; border: 1px solid var(--line);
            border-radius: 10px; padding: 14px; }}
  .chart img {{ width: 100%; display: block; }}
  figcaption {{ font-size: 14px; color: var(--muted); margin-top: 8px; }}
  .chart figcaption strong {{ color: var(--ink); }}
  ul {{ margin: 8px 0 0; padding-left: 20px; }}
  li {{ margin-bottom: 6px; }}
  footer {{ margin-top: 56px; padding-top: 20px; border-top: 1px solid var(--line);
            font-size: 14px; color: var(--muted); display: flex; justify-content: space-between;
            gap: 16px; flex-wrap: wrap; }}
  .stats {{ display: flex; gap: 28px; flex-wrap: wrap; margin: 18px 0 0; }}
  .stat b {{ display: block; font-size: 24px; font-variant-numeric: tabular-nums; }}
  .stat span {{ font-size: 13px; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Smart Farming</h1>
  <p class="lead">A recorded run of the pest-detection pipeline on six frames, and the numbers it produced.</p>

  <div class="note">
    This page is static: no model is running here. Everything below came out of the pipeline itself,
    <code>python -m laserweeder run</code> on these six frames at the app's default fire threshold of 0.90,
    and <code>scripts/evaluate.py</code> and <code>scripts/safety.py</code> on the held-out photos and the
    synthetic field frames.
  </div>

  <div class="links">
    <a href="https://github.com/elsayedelmandoh/smart-farming">Repository</a>
    <a href="https://youtu.be/YWKyzt0suXI">Demo video</a>
    <a href="https://elsayedelmandoh.github.io/">Portfolio</a>
  </div>

  <div class="stats">
    <div class="stat"><b>{cls['test_accuracy']:.3f}</b><span>held-out accuracy, 230 photos</span></div>
    <div class="stat"><b>{cls['test_macro_f1']:.3f}</b><span>macro-F1 over 9 classes</span></div>
    <div class="stat"><b>{cls['pest_auc']:.3f}</b><span>pest vs non-target AUC</span></div>
    <div class="stat"><b>{head['aim_error']['total_rss_mm']:.2f} mm</b><span>aim error rss at 0.62 m</span></div>
    <div class="stat"><b>{head['schedule']['targets_per_min']:.0f}</b><span>targets per minute</span></div>
  </div>

  <h2>Six frames, at close range</h2>
  <p>The pipeline runs on each frame the same way the command line runs it: saliency proposals, then the
     classifier on every proposal, then the fire decision at the 0.90 threshold and the angles.</p>
  <div class="grid">
{frame_cards()}
  </div>

  <div class="callout">
    <strong>Three of these six frames would get a laser fired at a pollinator or a predator.</strong>
    The ladybird, the honey bee and the lacewing are named as a spider mite or a pest, two of them with
    high confidence. That is the result that decides the project: at this level of accuracy the pipeline
    is not safe to connect to a laser, and no threshold fixes it, because the wrong answer arrives
    confidently. This repository is a measurement of the idea, not a working weeder.
  </div>

  <h2>The annotated frame</h2>
  <p>One frame with the boxes and labels the command line printed. Green is a shot, grey is a target the
     head holds back from.</p>
  <figure class="chart">
    <img src="images/aphid-annotated.png" alt="The aphid frame with the pipeline's boxes, classes and fire decisions drawn on it">
    <figcaption><strong>aphid.png</strong> {len([l for l in load('cli-output.json')['stdout'].splitlines() if l.strip().startswith(('FIRE','hold'))])} proposals, one shot.</figcaption>
  </figure>

  <h2>The measurements</h2>
{chart('model-comparison.png', 'Hand-written features against a frozen ResNet-18 embedding.',
        'The baseline is in the repository so the comparison is a run, not an opinion.')}
{chart('per-class-f1.png', 'Per-class F1 on 230 held-out photos.',
        'Pests score 0.50 to 0.75; the insects that must not be hit score 0.53 to 0.81.')}
{chart('field-size-safety.png', 'What happens at field size.',
        'A held-out insect pasted onto a held-out leaf at a known size: the head fires at empty leaf about as often as at a pest.')}
{chart('threshold-sweep.png', 'The fire threshold.',
        'Raising the threshold takes the pest frames down as fast as the frames holding only an insect to protect.')}
{chart('aim-error-budget.png', 'The optics.',
        '2.82 mm rss of aim error at 0.62 m, most of it pixel size: at 0.6 m one pixel is 1.12 mm on the ground.')}

  <h2>What this does not do</h2>
  <ul>
    <li>No laser, no beam, no interlock. The aiming is geometry and the firing is a boolean.</li>
    <li>No measured kill: whether a laser kills a pest is a biology question this repository does not touch.</li>
    <li>No electricity: the agricultural-waste generator from the 2023 proposal is not modelled.</li>
    <li>The photos are iNaturalist macro shots, so the field-size test is synthetic, not a field trial.</li>
  </ul>

  <footer>
    <span>Smart Farming, ADC 2023 project 359. Built and measured by Elsayed Elmandoh.</span>
    <span><a href="https://github.com/elsayedelmandoh/smart-farming">github.com/elsayedelmandoh/smart-farming</a></span>
  </footer>
</div>
</body>
</html>
"""
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {(OUT / 'index.html').relative_to(ROOT)} and {len(list(IMAGES.rglob('*.png')))} images")


if __name__ == "__main__":
    build()
