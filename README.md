# MalariaScan AI: malaria screening from blood-smear photos

> **Screening aid only. Not a diagnosis.** A positive or inconclusive result must be confirmed by a laboratory test and a clinician.

**Problem.** Malaria diagnosis by microscopy needs a trained technician to count infected red blood cells. In clinics without one, results are slow or wrong. MalariaScan takes a phone photo of a smear and returns the **parasitemia** (percentage of infected cells), flags uncertain cells for a human, shows **what the neural network looked at**, and **refuses bad photos** instead of guessing.

![report](reports/report.png)

## What it does

| Step | How |
|---|---|
| Image quality gate | sharpness, brightness, contrast; bad photos are rejected with "refocus and retake" |
| Background white-balance | removes stain / microscope colour cast without being fooled by cell density |
| Cell segmentation | OpenCV: threshold, hole fill, distance transform, **watershed** to split touching cells (finds 99.8% of cells) |
| **Cell classifier 1: gradient boosting** | 36 hand-made colour, dark-blob, texture and shape features |
| **Cell classifier 2: convolutional neural network** | a CNN on raw 40x40 pixels of each cell, **written from scratch in NumPy** (`src/cnn.py`): conv, ReLU, max-pool, global average pooling, backpropagation and Adam by hand |
| Blend | average of the two; which model ships is chosen by validation AUC, a rule fixed before looking at test results |
| **Grad-CAM heat-map** | shows the part of each cell that made the CNN say "infected" |
| Isotonic calibration, recall-first threshold, split-conformal prediction | probabilities mean what they say, and cells the model cannot decide are marked *uncertain* and sent to a human |
| Calibrated parasitemia with 95% interval, confident-only count and upper bound | the clinical number, with honest uncertainty |
| Patient-level split | no patient appears in both train and test |
| Robustness test | blur, dark, noise, JPEG, glare |
| PDF report, drift monitor (PSI), FastAPI, web page, Docker, tests | production habits |

The CNN is hand-written so that it needs no PyTorch, runs and is tested anywhere, and every gradient is checked against numeric gradients (`tests/test_cnn.py`). The trade-off: it is small and slow compared with a PyTorch model, and on this data it is **not better** than the hand-made-feature model (see below).

## Results (synthetic smears, 100 patients x 3 slides, held-out patients)

Run `python -m src.train` to reproduce (about 10 minutes on 2 CPU cores).

### Cell level: 2,844 test cells from held-out patients (14.6% infected)

| Model | ROC-AUC | PR-AUC | Calibration error (ECE) | Recall | Precision | Specificity |
|---|---|---|---|---|---|---|
| Gradient boosting (v1 model) | **0.986** | 0.930 | 0.018 | 0.959 | 0.709 | 0.933 |
| CNN alone | 0.963 | 0.864 | 0.027 | 0.935 | 0.538 | 0.863 |
| Blend (shipped; best validation AUC) | 0.983 | **0.940** | **0.016** | 0.940 | 0.709 | 0.934 |

Recall / precision are at each model's recall-first threshold. Conformal coverage of the shipped model is 98.9% (target 90%), with 7.9% of cells marked uncertain.

### Slide level: parasitemia error of the shipped model (mean absolute error, percentage points; 60 test slides)

| Photo condition | Error | Rejected by quality gate |
|---|---|---|
| Clean | **3.0** | 0 |
| Noise | 4.5 | 0 |
| JPEG compression | 5.3 | 26 |
| Glare | 4.1 | 6 |
| Dark | 2.7 | 45 (error is on the few that passed) |
| Strong blur | no result | 60 (all) |

### Is the Grad-CAM explanation honest?
A heat-map can look convincing and be wrong, so it was measured. In the synthetic data the position of each parasite is known. For the 415 truly infected test cells, the heat-map peak lands within 8 pixels of a parasite **90.1%** of the time. A random point inside the cell does so **20.5%** of the time. (A first version with 32x32 inputs and the neighbouring background left in scored 3.3%, worse than random, because the network was using the background. Blanking everything outside the segmented cell and using 40x40 inputs fixed it.)

## Honest reading of these numbers
- **This is synthetic data.** Smears are generated (`src/synth.py`) with patient-specific stain colours, faint early-stage rings and look-alike debris, so the task is not trivial, but **real smears are harder.** These are not clinical accuracy figures. Retrain on real data (below) and report those numbers instead.
- **The CNN did not beat gradient boosting here**: AUC 0.963 vs 0.986. The blend is about equal to gradient boosting (AUC 0.983 vs 0.986, PR-AUC 0.940 vs 0.930); that difference is small and no claim is made that blending helps. A CNN is expected to matter more on real images, where hand-made features are weaker. That is untested until you run the real dataset.
- The "recall-first" threshold was set on a calibration split to catch 95% of infected cells; on the test patients the shipped model catches 94.0%, so it is not a guarantee.
- **Background white-balance did not help** on this data: AUC without it 0.987, with it 0.986. It is kept because stain colour varies on real slides, but its benefit is not proven.
- The Grad-CAM heat-map is drawn whether or not a cell is infected: for a healthy cell with debris it highlights the most infection-like spot, so always read it together with the probability printed on each tile.
- Single-photo estimates can be off by more than the average error. Treat the 95% interval and the review flag as part of the answer.
- The drift monitor needs **30+ photos**: with 8 photos the PSI score alone varied up to 2.9 on identical data (false alarms).
- Illustrative risk bands (LOW / MODERATE / HIGH) are demo values; real clinical thresholds must be set by clinicians.

## Run it on your laptop (Windows, VS Code, PowerShell)

```powershell
cd malariascan
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train                 # synthetic smears; trains both models; about 10 minutes
python -m pytest -q tests           # 12 tests, including the gradient check
uvicorn api.main:app --reload       # http://127.0.0.1:8000/docs
```
Then open `web\index.html` in the browser (for local use change `API` at the top of the script to `http://127.0.0.1:8000`) and upload a file from `sample\`. `sample\bad\` holds a blurry and a dark photo that the quality gate rejects. The API code was syntax-checked here but the server itself was not started in the build environment; the model, pipeline, report and tests were run.

## Use real data (do this before quoting numbers)

1. Download the Kaggle **"Malaria Cell Images Dataset"** (NIH, 27,558 cells) and extract it so you have `data\cell_images\Parasitized` and `data\cell_images\Uninfected`.
2. Quick test first: `python -m src.train --source kaggle --dir data\cell_images --limit 4000 --epochs 8`
3. Full run: `python -m src.train --source kaggle --dir data\cell_images` (expect tens of minutes, since the CNN runs on CPU).
4. Splits are by **patient** (taken from the file name prefix), not by cell.
5. Put the new numbers in the tables above and say what they are. This path was tested here only with generated files laid out like the real dataset (to check the loader works), **never with the real images**. Note it trains on single-cell crops, so the whole-smear segmentation, parasitemia and robustness tests still use synthetic slides until you add real smear photos (for example the BBBC041 malaria smear set).

## Project layout

```
src/synth.py      synthetic smear generator + field degradations
src/cvcore.py     quality gate, white-balance, segmentation (OpenCV + watershed)
src/features.py   scale-free per-cell features (colour, dark blobs, texture, shape)
src/cnn.py        the CNN, backpropagation, Adam, augmentation, Grad-CAM (NumPy only)
src/blend.py      glue: gradient boosting + CNN share one feature matrix
src/model.py      isotonic calibration + recall-first threshold + conformal prediction
src/pipeline.py   analyze(): photo -> parasitemia, cell calls, annotated image, Grad-CAM panel
src/train.py      patient-level split, 3-model comparison, Grad-CAM check, robustness test, plots
src/report.py     PDF report      src/monitor.py   PSI drift check
api/main.py       FastAPI: /health  /analyze  /report
web/index.html    drag-and-drop page      tests/    12 tests
```
