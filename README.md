# 🔬 MalariaScan — malaria screening from blood-smear photos

> **Screening aid only. Not a diagnosis.** A positive or inconclusive result must be confirmed by a laboratory test and a clinician.

**Problem.** Malaria diagnosis by microscopy needs a trained technician to count infected red blood cells. In clinics without one, results are slow or wrong. MalariaScan takes a phone photo of a smear and returns the **parasitemia** (percentage of infected cells), flags uncertain cells for a human, and **refuses bad photos** instead of guessing.

## What makes it more than "a CNN on cell images"

| Feature | Why it matters |
|---|---|
| Works on a **whole smear photo**: OpenCV threshold → hole fill → distance transform → **watershed** to split touching cells | Real input is a field of view, not pre-cropped cells |
| **Image quality gate** (sharpness, brightness, contrast) | Bad photos are rejected with "refocus and retake" |
| **Background white-balance normalisation** | Removes stain/microscope colour cast without being fooled by cell density |
| **Isotonic calibration** | Probabilities mean what they say (ECE 0.018) |
| **Recall-first threshold** and **split-conformal prediction** | Cells the model cannot decide are marked *uncertain* and sent to a human |
| **Calibrated parasitemia estimate** with 95% interval, confident-only count and upper bound | Reports the clinical number, with honest uncertainty |
| **Patient-level** train/calibration/test split | No patient appears on both sides, so no leakage |
| **Robustness test**: blur, dark, noise, JPEG, glare | Measures what happens on phone-quality photos |
| **PDF report**, **drift monitor** (PSI), tests, Docker, FastAPI | Production habits |

## Results (synthetic smears, 60 patients × 3 slides, held-out patients)

Run `python -m src.train` to reproduce (about 90 seconds).

| Cell level (test) | |
|---|---|
| Cells (matched to truth) | 1,814 (segmentation found 99.7% of true cells) |
| ROC-AUC / PR-AUC | **0.980 / 0.903** |
| Brier / calibration error (ECE) | 0.035 / 0.018 |
| At the recall-first threshold: recall / precision / specificity | **1.00** / 0.30 / 0.59 |
| Conformal coverage (target 90%) / cells marked uncertain | **98.9%** / 10.5% |

| Slide level: parasitemia error (mean absolute error, percentage points) | |
|---|---|
| Clean photos | **3.7** (correlation with truth 0.96, bias +0.2) |
| Noise | 5.8 |
| JPEG compression | 6.8 (19 of 39 photos rejected by quality gate) |
| Glare | 3.5 (6 of 39 rejected) |
| Dark | 3.6 (31 of 39 rejected) |
| Strong blur | all 39 rejected, no result given |

### Honest reading of these numbers
- **This is synthetic data.** Smears are generated (`src/synth.py`) with patient-specific stain colours, faint early-stage rings and look-alike debris, so the task is not trivial, but **real smears are harder.** Do not quote these as clinical accuracy. Retrain on real data (below) and report those numbers.
- The recall-first threshold catches every infected cell in the test set, but at a cost: precision 0.30. That is the trade-off of "never miss an infection"; the *uncertain* flag and the calibrated parasitemia estimate exist so the precision hit does not distort the final number.
- **Ablation:** background white-balance gave the same cell-level AUC (0.980 vs 0.980) as no normalisation on this data, so on synthetic data its benefit is not proven. A first attempt, whole-image Reinhard normalisation, was *worse* than doing nothing (cell AUC 0.965, and clean-photo parasitemia error 4.8 points vs 3.7 with white-balance) because its statistics depend on how many cells are in the picture. That is why it was replaced. Slide-level error was not measured for the no-normalisation model, so no claim is made there.
- Single-photo estimates can be off by more than the average error. Treat the 95% interval and the review flag as part of the answer.
- The drift monitor needs **30+ photos**: with 8 photos the PSI score alone varied up to 2.9 on identical data (false alarms).

## Run it on your laptop (Windows, VS Code, PowerShell)

```powershell
cd malariascan
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train                 # trains on synthetic smears, writes models/ and reports/
python -m pytest -q tests           # 8 tests
uvicorn api.main:app --reload       # http://127.0.0.1:8000/docs
```
Then open `web\index.html` in the browser (for local use change `API` at the top of the script to `http://127.0.0.1:8000`) and upload a file from `sample\`. `sample\bad\` holds a blurry and a dark photo to see the quality gate work.

## Use real data (do this before quoting numbers)

1. Download the Kaggle **"Malaria Cell Images Dataset"** (NIH, 27,558 cells) and extract it so you have `data\cell_images\Parasitized` and `data\cell_images\Uninfected`.
2. `python -m src.train --source kaggle --dir data\cell_images` (add `--limit 4000` first for a quick test).
3. Splits are by **patient** (taken from the file name prefix), not by cell.
4. Put the new numbers in the table above, and say what they are. Note this path trains on single-cell crops, so the whole-smear segmentation, parasitemia and robustness tests still use synthetic slides until you add real smear photos (for example the BBBC041 malaria smear set with bounding boxes).

## Project layout

```
src/synth.py      synthetic smear generator + field degradations
src/cvcore.py     quality gate, white-balance, segmentation (OpenCV + watershed)
src/features.py   scale-free per-cell features (colour, dark blobs, texture, shape)
src/model.py      gradient boosting + isotonic calibration + conformal prediction
src/pipeline.py   analyze(): photo -> parasitemia, cell calls, annotated image
src/train.py      patient-level split, metrics, robustness test, plots
src/report.py     PDF report      src/monitor.py   PSI drift check
api/main.py       FastAPI: /health  /analyze  /report
web/index.html    drag-and-drop page      tests/    8 tests
```

## Deploy (same way as RiskVault AI)
Push to GitHub → Render → New Web Service → Docker. The Dockerfile trains the model at build time. Then set `API` in `web/index.html` to your Render URL.

## Roadmap
- [x] Layer 1 – OpenCV pipeline, model, API, web page
- [x] Layer 2 – quality gate, calibration, conformal uncertainty, patient-level split, robustness test, drift monitor
- [ ] Layer 3 – CNN (PyTorch, Colab) and ONNX export for offline use in the browser
- [ ] Layer 4 – stain-shift experiment, self-supervised pretraining at low labels, active learning curve
- [ ] Parasite stage detection (needs bounding-box data)

*Limitations: trained on synthetic data by default; not clinically validated; not a medical device.*
