"""Pull a reproducible photo dataset from the public iNaturalist API.

No API key is needed. We only take research-grade observations whose photo
licence allows reuse (CC0 / CC-BY / CC-BY-SA), and we record the observation
id, observer and licence for every file in the manifest so attribution is
possible without re-querying the API.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .taxa import ALL_CLASSES, BACKGROUNDS, NON_TARGET, PESTS

API = "https://api.inaturalist.org/v1/observations"
LICENCES = "cc0,cc-by,cc-by-sa"


def _search(taxon_id: int, want: int, seed_pages: int = 4) -> list[dict]:
    """Return up to ``want`` observations that have at least one usable photo."""
    out: list[dict] = []
    for page in range(1, seed_pages + 1):
        params = {
            "taxon_id": taxon_id,
            "photos": "true",
            "quality_grade": "research",
            "photo_license": LICENCES,
            "per_page": 100,
            "page": page,
            "order_by": "created_at",
            "order": "desc",
        }
        r = requests.get(API, params=params, timeout=60)
        r.raise_for_status()
        results = r.json().get("results", [])
        if not results:
            break
        for obs in results:
            photos = [p for p in obs.get("photos", []) if p.get("url")]
            if not photos:
                continue
            ph = photos[0]
            dims = ph.get("original_dimensions") or {}
            w, h = dims.get("width", 0), dims.get("height", 0)
            if w and h and min(w, h) < 400:
                continue
            out.append(
                {
                    "observation_id": obs["id"],
                    "photo_id": ph["id"],
                    "photo_url": ph["url"],
                    "licence": ph.get("license_code") or "",
                    "observer": (obs.get("user") or {}).get("login", ""),
                    "observed_on": obs.get("observed_on") or "",
                    "taxon_name": (obs.get("taxon") or {}).get("name", ""),
                    "taxon_id": (obs.get("taxon") or {}).get("id"),
                    "place_guess": obs.get("place_guess") or "",
                    "width": w,
                    "height": h,
                }
            )
        if len(out) >= want * 2:
            break
        time.sleep(0.6)
    # deterministic pick so re-running gives the same set
    out.sort(key=lambda d: d["photo_id"])
    return out[:want]


def _medium_url(square_url: str) -> str:
    # iNaturalist serves square/thumb/small/medium/large/original from one path
    for suffix in ("square", "thumb", "small"):
        if square_url.endswith(f"{suffix}.jpg"):
            return square_url[: -len(f"{suffix}.jpg")] + "medium.jpg"
    return square_url


def _download(job: tuple[Path, dict]) -> dict | None:
    dest, row = job
    if dest.exists() and dest.stat().st_size > 1000:
        return None
    try:
        r = requests.get(_medium_url(row["photo_url"]), timeout=60)
        if r.status_code != 200 or len(r.content) < 1000:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return None
    except Exception:
        return None


def build(root: Path, per_class: int, backgrounds: int) -> None:
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    plan: list[tuple[str, str, str, int]] = []
    for cls, (name, tid) in PESTS.items():
        plan.append(("insects", cls, tid, per_class))
    for cls, (name, tid) in NON_TARGET.items():
        plan.append(("insects", cls, tid, per_class))
    for cls, (name, tid) in BACKGROUNDS.items():
        plan.append(("backgrounds", cls, tid, backgrounds))

    jobs: list[tuple[Path, dict]] = []
    for kind, cls, tid, want in plan:
        rows = _search(tid, want)
        print(f"{cls:12s} {kind:12s} taxon={tid:<7d} found={len(rows)}", flush=True)
        for row in rows:
            dest = raw / kind / cls / f"{row['observation_id']}.jpg"
            row = dict(row, **{"kind": kind, "label": cls})
            manifest.append(row)
            jobs.append((dest, row))

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_download, jobs))

    ok = [m for m in manifest if (raw / m["kind"] / m["label"] / f"{m['observation_id']}.jpg").exists()]
    for m in ok:
        m["path"] = str((Path("data/raw") / m["kind"] / m["label"] / f"{m['observation_id']}.jpg"))
    (root / "data" / "manifest.json").write_text(json.dumps(ok, indent=1))
    with (root / "data" / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ok[0].keys()))
        w.writeheader()
        w.writerows(ok)
    counts: dict[str, int] = {}
    for m in ok:
        counts[f"{m['kind']}/{m['label']}"] = counts.get(f"{m['kind']}/{m['label']}", 0) + 1
    print(json.dumps(counts, indent=1))
    print("images:", len(ok))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--per-class", type=int, default=110)
    ap.add_argument("--backgrounds", type=int, default=40)
    a = ap.parse_args(argv)
    build(Path(a.root), a.per_class, a.backgrounds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
