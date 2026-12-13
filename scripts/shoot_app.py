#!/usr/bin/env python3
"""Drive the Gradio app in a real browser and capture what it shows.

The screenshots are the app's own UI, produced by a headless Chrome against the
locally running server. They are the only source of the app frames in the video.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/tmp/appshots")
URL = "http://127.0.0.1:7860"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("*.png"):
        f.unlink()
    frames = sorted((ROOT / "assets" / "frames").glob("*.png"))
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.goto(URL, wait_until="load", timeout=60000)
        page.wait_for_timeout(3500)
        page.screenshot(path=str(OUT / "00-loaded.png"))
        print("loaded", flush=True)
        for i, f in enumerate(frames, start=1):
            try:
                page.set_input_files("input[type=file]", str(f))
            except Exception as e:
                print("upload failed", f.name, e, flush=True)
                break
            page.wait_for_timeout(4200)
            page.screenshot(path=str(OUT / f"{i:02d}-{f.stem}.png"))
            print("shot", f.stem, flush=True)
            if f.stem == "aphid":
                page.mouse.wheel(0, 700)
                page.wait_for_timeout(900)
                page.screenshot(path=str(OUT / "07-angles.png"))
                page.mouse.wheel(0, -700)
                page.wait_for_timeout(600)
        browser.close()
    print(sorted(p.name for p in OUT.glob("*.png")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
