"""Train + evaluate three cell classifiers on the same held-out patients:
   gbm   = gradient boosting on hand-made features (the v1 model)
   cnn   = convolutional neural network on raw 32x32 pixels (hand-written NumPy, see src/cnn.py)
   blend = average of the two
   python -m src.train                      (synthetic smears, runs anywhere)
                       python -m src.train --source kaggle --dir data/cell_images   (real NIH cell crops)
Splits are by PATIENT, never by cell, so no patient appears in both train and test."""
import argparse, json, os, glob
import numpy as np, pandas as pd, cv2, joblib
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
from .synth import make_slide, patient_style, degrade, DEGRADATIONS
from .cvcore import fit_reference, quality_gate
from .features import cell_features, NAMES
from .model import ScreeningModel, expected_calibration_error
from .pipeline import featurize, analyze
from .cnn import CNNClassifier, crops_to_matrix, masked, SIZE
from .blend import Cols, Blend
from sklearn.ensemble import HistGradientBoostingClassifier

NF = len(NAMES)

OUT, MODELS = "reports", "models"


def split_patients(pids, seed=0, fr=(0.6, 0.1, 0.1, 0.2)):
    pids = sorted(set(pids))
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    n = len(pids)
    a, b, c = int(fr[0] * n), int((fr[0] + fr[1]) * n), int((fr[0] + fr[1] + fr[2]) * n)
    return {"train": set(pids[:a]), "iso": set(pids[a:b]), "conf": set(pids[b:c]), "test": set(pids[c:])}


# ---------------- synthetic slide data ----------------
def build_slides(n_patients, slides_per, seed):
    rng = np.random.default_rng(seed)
    slides = []
    for p in range(n_patients):
        st = patient_style(rng)
        rate = float(rng.choice([0.0, 0.02, 0.08, 0.2, 0.35]))
        for s in range(slides_per):
            img, cells = make_slide(rng, st, n_cells=int(rng.integers(38, 55)), para_rate=rate)
            slides.append({"patient": p, "img": img, "cells": cells})
    return slides


def match_cells(found, truth):
    """label each segmented cell by the nearest ground-truth centre; drop unmatched ones."""
    X, y, miss = [], [], 0
    for c in found:
        d = [np.hypot(c["cx"] - t["cx"], c["cy"] - t["cy"]) for t in truth]
        j = int(np.argmin(d))
        if d[j] < 0.8 * truth[j]["r"]:
            X.append(c); y.append(truth[j]["label"])
        else:
            miss += 1
    return X, y, miss


def cells_of(slides, bundle):
    X, y = [], []
    for s in slides:
        found, F = featurize(s["img"], bundle)
        keep, labels, _ = match_cells(found, s["cells"])
        idx = {id(c): i for i, c in enumerate(found)}
        for c, l in zip(keep, labels):
            X.append(F[idx[id(c)]]); y.append(l)
    return np.vstack(X), np.array(y)


def true_parasitemia(slide):
    inner = [c for c in slide["cells"] if c["cx"] > 8 and c["cy"] > 8 and c["cx"] < 504 and c["cy"] < 504]
    return sum(c["label"] for c in inner) / max(len(inner), 1)


def cell_metrics(model, X, y):
    p = model.proba(X)
    dec_thr = (p >= model.threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, dec_thr, labels=[0, 1]).ravel()
    cov, unc = model.conformal_coverage(X, y)
    return {
        "n_cells": int(len(y)), "prevalence": round(float(y.mean()), 3),
        "auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4), "ece": round(expected_calibration_error(p, y), 4),
        "threshold": round(model.threshold, 4),
        "recall": round(tp / max(tp + fn, 1), 4), "precision": round(tp / max(tp + fp, 1), 4),
        "specificity": round(tn / max(tn + fp, 1), 4), "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "conformal_target": round(1 - model.alpha, 2), "conformal_coverage": round(cov, 4), "uncertain_fraction": round(unc, 4),
    }


def slide_metrics(bundle, slides):
    rows = []
    for tag in ["clean"] + DEGRADATIONS:
        err, rej = [], 0
        for s in slides:
            img = s["img"] if tag == "clean" else degrade(s["img"], tag)
            r = analyze(img, bundle, annotate=False)
            if r["status"] != "OK":
                rej += 1
            else:
                err.append(abs(r["parasitemia_pct"] / 100 - true_parasitemia(s)))
        rows.append({"condition": tag, "slides": len(slides), "rejected_by_quality_gate": rej,
                     "mae_parasitemia_pct_points": round(100 * float(np.mean(err)), 2) if err else None})
    return rows


def fit_models(D, a):
    """Train gbm and cnn once, then wrap three calibrated models (gbm / cnn / blend) around them."""
    gbm = Cols(HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=300, random_state=a.seed), 0, NF)
    cnn = Cols(CNNClassifier(seed=a.seed, epochs=a.epochs, verbose=True), NF, None)
    Xtr, ytr = D["train"]
    gbm.fit(Xtr, ytr)
    cnn.fit(Xtr, ytr)
    models = {}
    for name, clf in (("gbm", gbm), ("cnn", cnn), ("blend", Blend([gbm, cnn]))):
        models[name] = ScreeningModel(alpha=a.alpha, clf=clf).fit(*D["train"], *D["iso"], *D["conf"], refit=False)
    return models, cnn.clf.net


def pointing_game(slides, bundle, seed=0):
    """Does the CNN's heat-map peak land on the parasite? Compared with a random point inside the cell."""
    r = np.random.default_rng(seed)
    net = bundle["cnn"]
    tot = hit = rand = 0
    for s in slides:
        found, _ = featurize(s["img"], bundle)
        for c in found:
            d = [np.hypot(c["cx"] - t["cx"], c["cy"] - t["cy"]) for t in s["cells"]]
            j = int(np.argmin(d)); t = s["cells"][j]
            if d[j] >= 0.8 * t["r"] or not t.get("para"):
                continue
            cam, _ = net.cam(masked(c["crop"], c["mask"]))
            py, px = np.unravel_index(cam.argmax(), cam.shape)
            x0, y0, x1, y1 = c["bbox"]
            gx, gy = x0 + (px + 0.5) / SIZE * (x1 - x0), y0 + (py + 0.5) / SIZE * (y1 - y0)
            near = lambda x, y: min(np.hypot(x - a_, y - b_) for a_, b_, _ in t["para"]) <= 8
            ys, xs = np.nonzero(c["mask"]); k = int(r.integers(len(ys)))
            hit += near(gx, gy); rand += near(x0 + xs[k], y0 + ys[k]); tot += 1
    return {"infected_cells_checked": tot, "cam_peak_on_parasite": round(hit / max(tot, 1), 3),
            "random_point_in_cell_baseline": round(rand / max(tot, 1), 3)}


def run_synth(a):
    slides = build_slides(a.patients, a.slides_per_patient, a.seed)
    parts = split_patients([s["patient"] for s in slides], a.seed)
    S = {k: [s for s in slides if s["patient"] in v] for k, v in parts.items()}
    results = {"models": {}}
    ref = fit_reference([s["img"] for s in S["train"]])
    bundle = {"ref": ref, "normalize": True}
    D = {k: cells_of(S[k], bundle) for k in S}
    models, net = fit_models(D, a)
    for name, m in models.items():
        results["models"][name] = {"cells": cell_metrics(m, *D["test"])}
    val = {n: float(roc_auc_score(D["iso"][1], m.proba(D["iso"][0]))) for n, m in models.items()}
    best = max(val, key=val.get)          # rule fixed in advance: ship whichever model has the best validation AUC
    results["shipped_model"] = {"name": best, "validation_auc": {k: round(v, 4) for k, v in val.items()}}
    bundle.update({"model": models[best], "cnn": net, "models": models})
    for name, m in models.items():
        results["models"][name]["slides"] = slide_metrics({**bundle, "model": m}, S["test"])
    results["segmentation"] = seg_recall(S["test"], bundle)
    results["gradcam_pointing_game"] = pointing_game(S["test"], bundle)
    # ablation: does background white-balance help? (gbm only, same data)
    nb = {"ref": ref, "normalize": False}
    D2 = {k: cells_of(S[k], nb) for k in S}
    g = Cols(HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=300, random_state=a.seed), 0, NF)
    m2 = ScreeningModel(alpha=a.alpha, clf=g).fit(*D2["train"], *D2["iso"], *D2["conf"])
    results["gbm_without_stain_norm"] = {"cells": cell_metrics(m2, *D2["test"])}
    return bundle, results, S, D


def seg_recall(slides, bundle):
    tot = hit = 0
    for s in slides:
        found, _ = featurize(s["img"], bundle)
        _, labels, _ = match_cells(found, s["cells"])
        hit += len(labels)
        tot += len([c for c in s["cells"] if 8 < c["cx"] < 504 and 8 < c["cy"] < 504])
    return {"cells_in_truth": tot, "cells_found_and_matched": hit, "recall": round(hit / max(tot, 1), 3)}


# ---------------- real Kaggle (NIH) cell crops ----------------
def run_kaggle(a):
    rows = []
    for lab, name in ((1, "Parasitized"), (0, "Uninfected")):
        for f in glob.glob(os.path.join(a.dir, "**", name, "*.png"), recursive=True):
            rows.append((f, lab, os.path.basename(f).split("_")[0]))
    if not rows:
        raise SystemExit(f"No images found under {a.dir}. Expected {a.dir}/Parasitized and {a.dir}/Uninfected")
    if a.limit:
        rng = np.random.default_rng(a.seed); rng.shuffle(rows); rows = rows[: a.limit]
    X, y, g = [], [], []
    for f, lab, pid in rows:
        im = cv2.imread(f)
        if im is None:
            continue
        mask = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 15).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        v = cell_features(im, mask)
        if v is not None:
            X.append(np.hstack([v.ravel(), crops_to_matrix([masked(im, mask)])[0]])); y.append(lab); g.append(pid)
    X, y, g = np.vstack(X).astype(np.float32), np.array(y), np.array(g)
    parts = split_patients(g, a.seed)
    sel = {k: np.isin(g, list(v)) for k, v in parts.items()}
    D = {k: (X[s], y[s]) for k, s in sel.items()}
    models, net = fit_models(D, a)
    res = {"models": {n: {"cells": cell_metrics(m, *D["test"])} for n, m in models.items()},
           "patients": len(set(g)), "images": int(len(y)), "source": "kaggle (real NIH cell crops)"}
    return {"ref": None, "normalize": False, "model": models["blend"], "cnn": net, "models": models, "source": "kaggle"}, res


def save_plots(bundle, results, S, D):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = bundle["model"]; Xt, yt = D["test"]; p = m.proba(Xt)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    cm = np.array(results["models"][results["shipped_model"]["name"]]["cells"]["confusion"])
    ax[0, 0].imshow(cm, cmap="Blues"); ax[0, 0].set_title("Test confusion (shipped model), recall-first threshold")
    for (i, j), v in np.ndenumerate(cm): ax[0, 0].text(j, i, v, ha="center", va="center", fontsize=14)
    ax[0, 0].set_xticks([0, 1], ["healthy", "infected"]); ax[0, 0].set_yticks([0, 1], ["healthy", "infected"])
    ax[0, 0].set_xlabel("predicted"); ax[0, 0].set_ylabel("actual")
    bins = np.linspace(0, 1, 11); mid, fr = [], []
    for a_, b_ in zip(bins[:-1], bins[1:]):
        k = (p >= a_) & (p <= b_)
        if k.sum() >= 5: mid.append(p[k].mean()); fr.append(yt[k].mean())
    ax[0, 1].plot([0, 1], [0, 1], "--", c="grey"); ax[0, 1].plot(mid, fr, "o-", c="#0f9d8a")
    ax[0, 1].set_title("Reliability (calibration)"); ax[0, 1].set_xlabel("predicted probability"); ax[0, 1].set_ylabel("observed infected rate")
    sl = pd.DataFrame(results["models"][results["shipped_model"]["name"]]["slides"])
    ax[1, 0].bar(sl.condition, sl.mae_parasitemia_pct_points.fillna(0), color="#e6a700")
    ax[1, 0].set_title("Parasitemia error by photo condition"); ax[1, 0].set_ylabel("MAE (percentage points)")
    for i, r in sl.iterrows():
        if r.rejected_by_quality_gate: ax[1, 0].text(i, 0.02, f"{r.rejected_by_quality_gate}/{r.slides}\nrejected", ha="center", fontsize=8)
    r = analyze(S["test"][0]["img"], bundle)
    ax[1, 1].imshow(cv2.cvtColor(r["_annotated"], cv2.COLOR_BGR2RGB)); ax[1, 1].axis("off")
    ax[1, 1].set_title(f"Example: {r['infected']} infected / {r['cells_counted']} cells ({r['parasitemia_pct']}%)")
    plt.tight_layout(); plt.savefig(f"{OUT}/report.png", dpi=130); plt.close()
    cv2.imwrite(f"{OUT}/example_annotated.png", r["_annotated"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "kaggle"])
    ap.add_argument("--dir", default="data/cell_images")
    ap.add_argument("--patients", type=int, default=100)
    ap.add_argument("--slides-per-patient", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="kaggle: use at most N images (fast test)")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=24, help="CNN training epochs")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); os.makedirs(MODELS, exist_ok=True)
    if a.source == "synthetic":
        bundle, results, S, D = run_synth(a)
        save_plots(bundle, results, S, D)
        pd.DataFrame([{"sharpness": quality_gate(s["img"])["sharpness"], "brightness": quality_gate(s["img"])["brightness"],
                       "contrast": quality_gate(s["img"])["contrast"], "cells": len(featurize(s["img"], bundle)[0])}
                      for s in S["train"]]).to_csv(f"{MODELS}/train_ref.csv", index=False)
    else:
        bundle, results = run_kaggle(a)
    bundle["feature_names"] = NAMES
    bundle.pop("models", None)   # the comparison copies are only needed for the metrics above
    joblib.dump(bundle, f"{MODELS}/bundle.joblib")
    json.dump(results, open(f"{OUT}/metrics.json", "w"), indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
