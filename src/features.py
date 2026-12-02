"""Scale-free per-cell features. Parasites show up as small, dark, purple blobs inside a red cell."""
import numpy as np
import cv2
from skimage.feature import local_binary_pattern

NAMES = (
    ["L_mean", "L_std", "A_mean", "A_std", "B_mean", "B_std", "S_mean", "S_std"]
    + ["G_p5", "G_p25", "G_p75", "G_p95", "dark_frac", "dark_blobs", "dark_max_frac", "darker_frac", "circularity"]
    + [f"lbp{i}" for i in range(10)]
    + ["edge_density"]
)


def cell_features(crop, mask):
    m = mask > 0
    n = int(m.sum())
    if n < 20:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    g = crop[:, :, 1].astype(np.float32)
    f = []
    for c in range(3):
        v = lab[:, :, c][m]
        f += [v.mean(), v.std()]
    s = hsv[:, :, 1][m]
    f += [s.mean(), s.std()]
    gv = g[m]
    med = np.median(gv)
    f += [np.percentile(gv, q) - med for q in (5, 25, 75, 95)]
    dark = ((g < med - 30) & m).astype(np.uint8)
    f.append(dark.sum() / n)
    k, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    areas = stats[1:, cv2.CC_STAT_AREA] if k > 1 else np.array([0])
    areas = areas[areas >= 3]
    f += [len(areas), (areas.max() / n) if len(areas) else 0.0]
    f.append(((g < med - 55) & m).sum() / n)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    a, p = cv2.contourArea(c), cv2.arcLength(c, True)
    f.append(4 * np.pi * a / (p * p + 1e-6))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, 8, 1, "uniform")
    f += list(np.histogram(lbp[m], bins=10, range=(0, 10))[0] / n)
    f.append(((cv2.Canny(gray, 40, 120) > 0) & m).sum() / n)
    return np.array(f, np.float32)
