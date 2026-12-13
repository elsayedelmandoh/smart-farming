#!/usr/bin/env python3
"""Train the 8-class pest / non-target classifier and write results/metrics.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from laserweeder.model import risk_coverage, train  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out = train(root)
    rep = out["report"]
    y_bin = np.array([0 if c in ("honey_bee", "ladybird", "lacewing", "hoverfly") else 1
                      for c in out["y_test"]])
    rep["risk_coverage"] = risk_coverage(y_bin, out["pest_prob_test"])
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "metrics.json").write_text(json.dumps(rep, indent=1))
    (root / "models").mkdir(exist_ok=True)
    joblib.dump(out["clf"], root / "models" / "pest_clf.joblib")
    print(json.dumps({k: rep[k] for k in
                      ("n_images", "test_accuracy", "test_macro_f1", "majority_baseline",
                       "binary", "C", "cv") if k != "binary"}, indent=1))
    print("binary AUC", rep["binary"]["auc"], "acc@0.5", rep["binary"]["accuracy_at_0.5"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
