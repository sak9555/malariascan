import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, joblib, pytest
from src.synth import make_slide, patient_style, degrade
from src.cvcore import quality_gate, segment_cells, normalize_stain, fit_reference
from src.pipeline import analyze, wilson, risk_band
from src.monitor import psi
from src.model import ScreeningModel

BUNDLE = os.path.join(os.path.dirname(__file__), "..", "models", "bundle.joblib")


def slide(seed=3, rate=0.2):
    rng = np.random.default_rng(seed)
    return make_slide(rng, patient_style(rng), para_rate=rate)


def test_segmentation_counts_cells():
    img, truth = slide()
    cells = [c for c in segment_cells(img) if not c["edge"]]
    assert abs(len(cells) - len(truth)) <= 3


def test_quality_gate_rejects_blur_and_accepts_clean():
    img, _ = slide()
    assert quality_gate(img)["ok"]
    bad = quality_gate(degrade(img, "blur"))
    assert not bad["ok"] and any("blurry" in r for r in bad["reasons"])


def test_white_balance_reduces_colour_cast():
    a, _ = slide(1); b, _ = slide(2)
    ref = fit_reference([a, b])
    from src.cvcore import background_colour
    d_before = np.abs(background_colour(a) - background_colour(b)).max()
    d_after = np.abs(background_colour(normalize_stain(a, ref)) - background_colour(normalize_stain(b, ref))).max()
    assert d_after <= d_before + 1e-6


def test_wilson_and_bands():
    lo, hi = wilson(10, 100)
    assert 0 < lo < 0.1 < hi < 1
    assert risk_band(0.0) == "NO PARASITES FOUND" and risk_band(0.2, 10, 0).startswith("HIGH")
    assert risk_band(0.013, 0, 2).startswith("INCONCLUSIVE")


def test_psi_detects_shift():
    r = np.random.default_rng(0)
    a = r.normal(0, 1, 2000)
    assert psi(a, r.normal(0, 1, 2000)) < 0.1
    assert psi(a, r.normal(2, 1, 2000)) > 0.25


def test_conformal_marks_ambiguous_cells_uncertain():
    m = ScreeningModel()
    m.qhat = 0.2
    d = m.decide(np.array([0.99, 0.01, 0.5]))
    assert list(d) == ["infected", "healthy", "uncertain"]


@pytest.mark.skipif(not os.path.exists(BUNDLE), reason="train first: python -m src.train")
def test_pipeline_end_to_end_orders_risk():
    b = joblib.load(BUNDLE)
    hi = analyze(slide(5, 0.35)[0], b, annotate=False)
    lo = analyze(slide(5, 0.0)[0], b, annotate=False)
    assert hi["status"] == lo["status"] == "OK"
    assert hi["parasitemia_pct"] > lo["parasitemia_pct"]
    assert analyze(degrade(slide(5)[0], "blur"), b)["status"] == "REJECTED"


def test_monitor_flags_degraded_photo_stream_but_not_normal_one():
    import pandas as pd
    from src.synth import DEGRADATIONS
    rng = np.random.default_rng(11)
    mk = lambda f, n: pd.DataFrame([quality_gate(f(make_slide(rng, patient_style(rng))[0])) for _ in range(n)])
    ref = mk(lambda x: x, 200)      # PSI is noisy with small samples, so use a large reference
    same = mk(lambda x: x, 60)
    bad = mk(lambda x: degrade(x, "blur"), 60)
    ok = psi(ref["sharpness"].values, same["sharpness"].values)
    drift = psi(ref["sharpness"].values, bad["sharpness"].values)
    # PSI is noisy with ~60 photos, so test separation rather than a single absolute cut-off
    assert drift > 0.25 and drift > 5 * ok


@pytest.mark.skipif(not os.path.exists(BUNDLE), reason="train first: python -m src.train")
def test_gradcam_panel_and_bad_samples():
    import cv2
    b = joblib.load(BUNDLE)
    assert b.get("cnn") is not None
    r = analyze(slide(5, 0.35)[0], b)
    assert r["status"] == "OK" and r["_gradcam"].ndim == 3
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ["smear_blurry", "smear_dark"]:
        img = cv2.imread(os.path.join(here, "..", "sample", "bad", f + ".png"))
        assert analyze(img, b, annotate=False)["status"] == "REJECTED"
