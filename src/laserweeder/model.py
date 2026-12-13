"""Train and evaluate the pest / non-target classifier.

Two feature sets are compared in the results, because the choice matters and
should be visible rather than asserted:
  * ``hog``: hand-written HOG + LBP + colour, numpy only;
  * ``cnn``: a frozen ImageNet ResNet-18 embedding (no fine-tuning).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .deep import embed_paths
from .features import describe
from .taxa import ALL_CLASSES, NON_TARGET, ROLE

SEED = 7


def load_manifest(root: Path) -> list[dict]:
    return json.loads((root / "data" / "manifest.json").read_text())


def build_features(root: Path, kind: str = "cnn", size: int = 224):
    """Return X, y, paths for the insect photos in the manifest."""
    rows = [m for m in load_manifest(root) if m["kind"] in ("insects", "negatives")]
    y = np.array([m["label"] for m in rows])
    paths = np.array([m["path"] for m in rows])
    cache = root / "data" / f"features_{kind}{size if kind == 'cnn' else ''}_{len(rows)}.npz"
    if cache.exists():
        d = np.load(cache)
        if len(d["y"]) == len(y):
            return d["X"], d["y"], d["paths"]
    t = time.perf_counter()
    if kind == "cnn":
        X = embed_paths([root / p for p in paths], size=size)
    else:
        feats = []
        for p in paths:
            with Image.open(root / p) as im:
                feats.append(describe(im, size))
        X = np.stack(feats)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, paths=paths)
    print(f"features[{kind}] {X.shape} in {time.perf_counter() - t:.1f}s", flush=True)
    return X, y, paths


def make_clf(name: str = "lr"):
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
    if name == "svc":
        return make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=SEED))
    raise ValueError(name)


def pest_probability(clf, X) -> np.ndarray:
    """Collapse the multi-class model to P(this is a pest)."""
    proba = clf.predict_proba(X)
    classes = list(clf.classes_)
    idx = [i for i, c in enumerate(classes) if ROLE[c] == "pest"]
    return proba[:, idx].sum(axis=1)


def _bin(y) -> np.ndarray:
    return np.array([1 if ROLE[v] == "pest" else 0 for v in y])


def compare(root: Path) -> list[dict]:
    """Feature set x model, one stratified split, same seed for every row."""
    rows = []
    for kind, size in (("hog", 64), ("cnn", 224)):
        X, y, _ = build_features(root, kind, size)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
        for mname in ("lr", "svc"):
            t = time.perf_counter()
            clf = make_clf(mname).fit(X[tr], y[tr])
            fit_s = time.perf_counter() - t
            f1 = f1_score(y[te], clf.predict(X[te]), average="macro")
            auc = roc_auc_score(_bin(y[te]), pest_probability(clf, X[te]))
            rows.append({"features": kind, "model": mname, "dims": int(X.shape[1]),
                         "macro_f1": float(f1), "pest_auc": float(auc),
                         "fit_s": round(fit_s, 2)})
            print(rows[-1], flush=True)
    return rows


def cv_report(X, y, clf_name: str = "lr", folds: int = 5) -> dict:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    f1s, aucs = [], []
    for tr, te in skf.split(X, y):
        clf = make_clf(clf_name).fit(X[tr], y[tr])
        f1s.append(f1_score(y[te], clf.predict(X[te]), average="macro"))
        aucs.append(roc_auc_score(_bin(y[te]), pest_probability(clf, X[te])))
    return {"folds": folds, "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "pest_auc_mean": float(np.mean(aucs)), "pest_auc_std": float(np.std(aucs))}


def risk_coverage(y_bin: np.ndarray, p: np.ndarray) -> list[dict]:
    """At every fire threshold: how much of the field we act on, and how often
    what we fire at is really a pest."""
    rows = []
    for t in np.round(np.arange(0.30, 1.001, 0.02), 3):
        fire = p >= t
        n = int(fire.sum())
        if n == 0:
            rows.append({"threshold": float(t), "coverage": 0.0, "precision": None,
                         "n_fired": 0, "false_fires": 0})
            continue
        tp = int((y_bin[fire] == 1).sum())
        rows.append({"threshold": float(t), "coverage": float(fire.mean()),
                     "precision": tp / n, "n_fired": n, "false_fires": n - tp})
    return rows


def synth_features(root: Path, train_paths, train_labels, n: int = 800, seed: int = 11):
    """Synthetic field-scale crops, built from training photos only."""
    from .augment import make_crops
    from .deep import embed
    bgs = sorted(str(root / m["path"]) for m in load_manifest(root) if m["kind"] == "backgrounds")
    cache = root / "data" / f"synth_{n}_{seed}_{len(train_paths)}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"]
    crops, ys = make_crops(root, list(train_paths), list(train_labels), bgs, n=n, seed=seed)
    X = embed(crops, size=224)
    np.savez_compressed(cache, X=X, y=ys)
    return X, ys


def train_final(root: Path, kind: str = "cnn", model: str = "lr", size: int = 224,
                synth: int = 800):
    X, y, paths = build_features(root, kind, size)
    Xtr, Xte, ytr, yte, ptr, pte = train_test_split(
        X, y, paths, test_size=0.2, stratify=y, random_state=SEED)
    n_synth = 0
    if synth:
        keep = np.array([ROLE[v] != "none" for v in ytr])
        Xs, ys = synth_features(root, ptr[keep], ytr[keep], n=synth)
        Xtr = np.concatenate([Xtr, Xs])
        ytr = np.concatenate([ytr, ys])
        n_synth = len(ys)
    clf = make_clf(model).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    labels = [c for c in ALL_CLASSES if c in set(y)]
    p_pest = pest_probability(clf, Xte)
    rep = {
        "features": kind, "model": model, "feature_dim": int(X.shape[1]),
        "n_images": int(len(y)), "n_train": int(len(ytr)), "n_synth": int(n_synth),
        "n_test": int(len(yte)),
        "classes": labels,
        "test_accuracy": float(accuracy_score(yte, pred)),
        "test_macro_f1": float(f1_score(yte, pred, average="macro")),
        "majority_baseline": float(np.bincount([labels.index(v) for v in yte]).max() / len(yte)),
        "per_class": classification_report(yte, pred, labels=labels, output_dict=True,
                                           zero_division=0),
        "confusion_matrix": confusion_matrix(yte, pred, labels=labels).tolist(),
        "pest_auc": float(roc_auc_score(_bin(yte), p_pest)),
        "binary_accuracy_at_0.5": float(((p_pest >= 0.5).astype(int) == _bin(yte)).mean()),
        "cv": cv_report(X, y, model),
        "risk_coverage": risk_coverage(_bin(yte), p_pest),
    }
    prec, rec, _ = precision_recall_curve(_bin(yte), p_pest)
    rep["pr_curve"] = {"precision": prec[::5].tolist(), "recall": rec[::5].tolist()}
    return {"clf": clf, "report": rep, "X_test": Xte, "y_test": yte,
            "paths_test": pte, "pest_prob_test": p_pest}
