"""Input drift monitor: compares new photos against the training photos (PSI on image statistics).
Run:  python -m src.monitor path/to/folder_of_new_photos      exit code 2 => photos look different, review/retrain."""
import sys, glob, os
import numpy as np, pandas as pd, cv2, joblib
from .cvcore import quality_gate
from .pipeline import featurize


def psi(ref, new, bins=10):
    bins = int(max(3, min(bins, len(new) // 10)))  # ~10 photos per bin, otherwise PSI is mostly noise
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(new, edges)[0] / len(new)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def main(folder):
    ref = pd.read_csv("models/train_ref.csv")
    bundle = joblib.load("models/bundle.joblib")
    rows = []
    for f in glob.glob(os.path.join(folder, "*")):
        img = cv2.imread(f)
        if img is None:
            continue
        q = quality_gate(img)
        rows.append({"sharpness": q["sharpness"], "brightness": q["brightness"], "contrast": q["contrast"],
                     "cells": len(featurize(img, bundle)[0])})
    if len(rows) < 30:
        sys.exit(f"need at least 30 photos (got {len(rows)}): PSI on fewer photos is mostly noise and gives false alarms")
    new = pd.DataFrame(rows)
    worst = 0.0
    for col in ref.columns:
        v = psi(ref[col].values, new[col].values)
        worst = max(worst, v)
        print(f"{col:11s} PSI={v:.3f}  {'OK' if v < 0.1 else 'WATCH' if v < 0.25 else 'DRIFT'}")
    print("RETRAIN / REVIEW" if worst >= 0.25 else "stable")
    sys.exit(2 if worst >= 0.25 else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample")
