"""Train + evaluate.  python -m src.train                      (synthetic smears, runs anywhere)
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


def run_synth(a):
    slides = build_slides(a.patients, a.slides_per_patient, a.seed)
    parts = split_patients([s["patient"] for s in slides], a.seed)
    S = {k: [s for s in slides if s["patient"] in v] for k, v in parts.items()}
    results = {}
    for normalize in (True, False):
        ref = fit_reference([s["img"] for s in S["train"]])
        bundle = {"ref": ref, "normalize": normalize}
        D = {k: cells_of(S[k], bundle) for k in S}
        m = ScreeningModel(alpha=a.alpha).fit(*D["train"], *D["iso"], *D["conf"])
        bundle["model"] = m
        key = "with_stain_norm" if normalize else "without_stain_norm"
        results[key] = {"cells": cell_metrics(m, *D["test"])}
        if normalize:
            main, Dmain = bundle, D
            results[key]["slides"] = slide_metrics(bundle, S["test"])
            results["segmentation"] = seg_recall(S["test"], bundle)
    return main, results, S, Dmain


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
            X.append(v); y.append(lab); g.append(pid)
    X, y, g = np.vstack(X), np.array(y), np.array(g)
    parts = split_patients(g, a.seed)
    sel = {k: np.isin(g, list(v)) for k, v in parts.items()}
    m = ScreeningModel(alpha=a.alpha).fit(X[sel["train"]], y[sel["train"]], X[sel["iso"]], y[sel["iso"]], X[sel["conf"]], y[sel["conf"]])
    res = {"kaggle_cells": {"cells": cell_metrics(m, X[sel["test"]], y[sel["test"]]), "patients": len(set(g)), "images": len(y)}}
    return {"ref": None, "normalize": False, "model": m, "source": "kaggle"}, res


def save_plots(bundle, results, S, D):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = bundle["model"]; Xt, yt = D["test"]; p = m.proba(Xt)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    cm = np.array(results["with_stain_norm"]["cells"]["confusion"])
    ax[0, 0].imshow(cm, cmap="Blues"); ax[0, 0].set_title("Test confusion (recall-first threshold)")
    for (i, j), v in np.ndenumerate(cm): ax[0, 0].text(j, i, v, ha="center", va="center", fontsize=14)
    ax[0, 0].set_xticks([0, 1], ["healthy", "infected"]); ax[0, 0].set_yticks([0, 1], ["healthy", "infected"])
    ax[0, 0].set_xlabel("predicted"); ax[0, 0].set_ylabel("actual")
    bins = np.linspace(0, 1, 11); mid, fr = [], []
    for a_, b_ in zip(bins[:-1], bins[1:]):
        k = (p >= a_) & (p <= b_)
        if k.sum() >= 5: mid.append(p[k].mean()); fr.append(yt[k].mean())
    ax[0, 1].plot([0, 1], [0, 1], "--", c="grey"); ax[0, 1].plot(mid, fr, "o-", c="#0f9d8a")
    ax[0, 1].set_title("Reliability (calibration)"); ax[0, 1].set_xlabel("predicted probability"); ax[0, 1].set_ylabel("observed infected rate")
    sl = pd.DataFrame(results["with_stain_norm"]["slides"])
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
    ap.add_argument("--patients", type=int, default=60)
    ap.add_argument("--slides-per-patient", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="kaggle: use at most N images (fast test)")
    ap.add_argument("--alpha", type=float, default=0.10)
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
    joblib.dump(bundle, f"{MODELS}/bundle.joblib")
    json.dump(results, open(f"{OUT}/metrics.json", "w"), indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
