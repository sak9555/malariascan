"""Classic computer-vision core: quality gate, stain normalisation, cell segmentation."""
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

MIN_AREA, MAX_AREA = 250, 2400


# ---------- 1. image quality gate ----------
def quality_metrics(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
    }


def quality_gate(img, min_sharp=25.0, bright=(110, 250), min_contrast=8.0):
    q = quality_metrics(img)
    reasons = []
    if q["sharpness"] < min_sharp:
        reasons.append("image is too blurry - refocus and retake")
    if q["brightness"] < bright[0]:
        reasons.append("image is too dark - increase light")
    if q["brightness"] > bright[1]:
        reasons.append("image is too bright / washed out")
    if q["contrast"] < min_contrast:
        reasons.append("image has almost no contrast - is this a stained smear?")
    return {"ok": not reasons, "reasons": reasons, **q}


# ---------- 2. stain / illumination normalisation: background white-balance ----------
# Whole-image Reinhard statistics depend on how many cells are in the picture (a high-parasitemia
# field has more cells), so we measure the BACKGROUND colour instead and rescale each channel to a
# common reference. This removes patient/microscope colour cast without being fooled by cell density.
def background_colour(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = gray >= np.percentile(gray, 70)
    return img[m].reshape(-1, 3).mean(0)


def fit_reference(images):
    return {"bg": np.mean([background_colour(i) for i in images], 0)}


def normalize_stain(img, ref):
    gain = ref["bg"] / np.maximum(background_colour(img), 1.0)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


# ---------- 3. segmentation: threshold -> fill -> watershed split of touching cells ----------
def segment_cells(img, pad=4):
    g = cv2.GaussianBlur(img[:, :, 1], (5, 5), 0)
    _, fg = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = ndi.binary_fill_holes(fg > 0)
    dist = ndi.distance_transform_edt(fg)
    dist = ndi.gaussian_filter(dist, 1.0)
    lab0, _ = ndi.label(fg)
    pk = peak_local_max(dist, min_distance=9, threshold_abs=6, labels=lab0, exclude_border=False)
    markers = np.zeros(fg.shape, np.int32)
    for i, (y, x) in enumerate(pk, 1):
        markers[y, x] = i
    labels = watershed(-dist, markers, mask=fg)
    h, w = fg.shape
    cells = []
    for i in range(1, labels.max() + 1):
        m = labels == i
        area = int(m.sum())
        if area < MIN_AREA or area > MAX_AREA:
            continue
        ys, xs = np.where(m)
        y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h), max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
        touches = ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1
        cells.append({
            "id": len(cells), "area": area,
            "cx": float(xs.mean()), "cy": float(ys.mean()),
            "bbox": (int(x0), int(y0), int(x1), int(y1)),
            "crop": img[y0:y1, x0:x1].copy(),
            "mask": (m[y0:y1, x0:x1] * 255).astype(np.uint8),
            "edge": bool(touches),
        })
    return cells
