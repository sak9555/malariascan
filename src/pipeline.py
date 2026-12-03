"""End-to-end analysis of one smear photo -> parasitemia, per-cell calls, annotated image."""
import numpy as np
import cv2
from .cvcore import quality_gate, normalize_stain, segment_cells
from .features import cell_features
from .cnn import crops_to_matrix, masked

MIN_CELLS = 15
DISCLAIMER = "Screening aid only - not a diagnosis. Confirm with a laboratory test (microscopy or RDT) and a clinician."
COLORS = {"infected": (60, 60, 230), "healthy": (90, 180, 70), "uncertain": (0, 165, 255)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def risk_band(par, confident=None, uncertain=0):
    # Illustrative bands for the demo - real clinical thresholds must be set by clinicians.
    if confident == 0:  # nothing called infected with confidence: do not turn leaked probability mass into a band
        return "INCONCLUSIVE - review" if uncertain else "NO PARASITES FOUND"
    if par < 0.002:
        return "NO PARASITES FOUND"
    if par < 0.01:
        return "LOW"
    if par < 0.05:
        return "MODERATE"
    return "HIGH - urgent review"


def featurize(img, bundle):
    """-> (cells, X) where each row of X is [hand-made features | 32x32x3 crop pixels]."""
    work = normalize_stain(img, bundle["ref"]) if bundle.get("normalize", True) else img
    cells = [c for c in segment_cells(work) if not c["edge"]]
    X, keep = [], []
    for c in cells:
        f = cell_features(c["crop"], c["mask"])
        if f is not None:
            X.append(f)
            keep.append(c)
    if not X:
        return keep, np.zeros((0, 1))
    return keep, np.hstack([np.vstack(X), crops_to_matrix([masked(c["crop"], c["mask"]) for c in keep])]).astype(np.float32)


def analyze(img, bundle, annotate=True):
    q = quality_gate(img)
    if not q["ok"]:
        return {"status": "REJECTED", "message": "; ".join(q["reasons"]), "quality": q, "disclaimer": DISCLAIMER}
    cells, X = featurize(img, bundle)
    if len(cells) < MIN_CELLS:
        return {"status": "REJECTED", "quality": q, "disclaimer": DISCLAIMER,
                "message": f"only {len(cells)} cells found (need >= {MIN_CELLS}); use a denser field of view"}
    model = bundle["model"]
    p = model.proba(X)
    dec = model.decide(p)
    n, k, u = len(cells), int((dec == "infected").sum()), int((dec == "uncertain").sum())
    par = float(np.mean(p))            # calibrated expected prevalence: unbiased even when many cells are "uncertain"
    lo, hi = wilson(par * n, n)        # approximate 95% interval on that estimate
    out = {
        "status": "OK",
        "cells_counted": n, "infected": k, "uncertain": u, "healthy": n - k - u,
        "parasitemia_pct": round(100 * par, 2),
        "parasitemia_ci95_pct": [round(float(100 * lo), 2), round(float(100 * hi), 2)],
        "parasitemia_confident_only_pct": round(100 * k / n, 2),
        "parasitemia_upper_bound_pct": round(100 * (k + u) / n, 2),
        "risk_band": risk_band(par, k, u),
        "needs_human_review": bool(u / n > 0.15 or (k == 0 and u > 0)),
        "quality": q,
        "cells": [{"id": c["id"], "bbox": list(c["bbox"]), "p_infected": round(float(pi), 3), "call": str(d)}
                  for c, pi, d in zip(cells, p, dec)],
        "disclaimer": DISCLAIMER,
    }
    if annotate:
        if bundle.get("cnn") is not None:
            out["_gradcam"] = gradcam_panel(cells, p, bundle["cnn"])
        vis = img.copy()
        for c, d in zip(cells, dec):
            x0, y0, x1, y1 = c["bbox"]
            cv2.rectangle(vis, (x0, y0), (x1, y1), COLORS[str(d)], 2)
        out["_annotated"] = vis
    return out


def gradcam_panel(cells, p, net, top=6, tile=110):
    """Most suspicious cells with a heat-map of what the CNN looked at (red = evidence for 'infected')."""
    order = np.argsort(-np.asarray(p))[:top]
    tiles = []
    for i in order:
        crop = masked(cells[int(i)]["crop"], cells[int(i)]["mask"])
        cam, _ = net.cam(crop)
        base = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_CUBIC)
        heat = cv2.applyColorMap((cv2.resize(cam, (tile, tile)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        both = cv2.addWeighted(base, 0.55, heat, 0.45, 0)
        t = np.hstack([base, both])
        cv2.putText(t, f"p={float(p[int(i)]):.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[j:j + 2]) for j in range(0, len(tiles), 2)]
    return np.vstack(rows) if rows else None
