"""Synthetic blood-smear slide generator.

Used so the whole pipeline runs and is testable without downloading any data.
Each patient has their own stain colours (this is what makes patient-level splits and
stain normalisation matter). Infected cells get a dark-purple ring/dot parasite; some
UNINFECTED cells get stain debris or platelets so the task is not trivial.
"""
import numpy as np
import cv2


def patient_style(rng):
    return {
        "bg": np.clip(np.array([238, 228, 242]) + rng.normal(0, 12, 3), 200, 255),
        "cell": np.clip(np.array([172, 150, 224]) + rng.normal(0, 20, 3), 120, 255),
        "para": np.clip(np.array([105, 40, 95]) + rng.normal(0, 10, 3), 20, 160),
        "debris": np.clip(np.array([140, 95, 135]) + rng.normal(0, 10, 3), 60, 200),
        "blur": float(rng.uniform(0.6, 1.4)),
        "gain": float(rng.uniform(0.9, 1.08)),
    }


def make_slide(rng, style, n_cells=45, size=512, para_rate=0.2, crowd=0.9):
    """Return (BGR uint8 image, list of dict(cx, cy, r, label))."""
    img = np.empty((size, size, 3), np.float32)
    img[:] = style["bg"]
    img += rng.normal(0, 2.5, img.shape)
    canvas = np.clip(img, 0, 255).astype(np.uint8)
    cells, tries = [], 0
    while len(cells) < n_cells and tries < 4000:
        tries += 1
        r = int(rng.integers(17, 24))
        x, y = int(rng.integers(r + 3, size - r - 3)), int(rng.integers(r + 3, size - r - 3))
        if any(np.hypot(x - c["cx"], y - c["cy"]) < crowd * (r + c["r"]) for c in cells):
            continue
        label = int(rng.random() < para_rate)
        cells.append({"cx": x, "cy": y, "r": r, "label": label})
    for c in cells:
        x, y, r = c["cx"], c["cy"], c["r"]
        col = np.clip(style["cell"] + rng.normal(0, 6, 3), 0, 255)
        cv2.circle(canvas, (x, y), r, col.tolist(), -1, cv2.LINE_AA)
        pallor = (0.5 * col + 0.5 * style["bg"]).tolist()
        cv2.circle(canvas, (x, y), int(r * 0.42), pallor, -1, cv2.LINE_AA)
        c["para"] = []
        if c["label"] == 1:
            for _ in range(int(rng.choice([1, 1, 1, 2]))):
                ang, d = rng.uniform(0, 6.28), rng.uniform(0.15, 0.55) * r
                px, py = int(x + d * np.cos(ang)), int(y + d * np.sin(ang))
                pr = int(rng.integers(2, 6))
                c["para"].append((px, py, pr))
                fade = rng.uniform(0.0, 0.65) if rng.random() < 0.35 else rng.uniform(0.0, 0.2)  # faint early-stage rings
                pc = ((1 - fade) * style["para"] + fade * col).tolist()
                cv2.circle(canvas, (px, py), pr, pc, 2 if pr > 2 else -1, cv2.LINE_AA)
                if rng.random() < 0.7:
                    cv2.circle(canvas, (px + 1, py), max(1, pr // 3), [v * 0.6 for v in pc], -1, cv2.LINE_AA)
        elif rng.random() < 0.45:  # uninfected but with debris / platelets / precipitate: hard negatives
            for _ in range(int(rng.integers(1, 3))):
                ang, d = rng.uniform(0, 6.28), rng.uniform(0.1, 0.9) * r
                px, py = int(x + d * np.cos(ang)), int(y + d * np.sin(ang))
                mix = rng.uniform(0.0, 0.7)  # some debris is almost as dark as a parasite
                dc = ((1 - mix) * style["debris"] + mix * style["para"]).tolist()
                if rng.random() < 0.3:
                    cv2.circle(canvas, (px, py), int(rng.integers(2, 4)), dc, 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (px, py), int(rng.integers(1, 4)), dc, -1, cv2.LINE_AA)
    out = cv2.GaussianBlur(canvas, (0, 0), style["blur"]).astype(np.float32) * style["gain"]
    out += rng.normal(0, 2.0, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8), cells


def degrade(img, kind, rng=None):
    """Field-like degradations used by the robustness test."""
    rng = rng or np.random.default_rng(0)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), 2.2)
    if kind == "dark":
        return np.clip(img.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
    if kind == "noise":
        return np.clip(img.astype(np.float32) + rng.normal(0, 14, img.shape), 0, 255).astype(np.uint8)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 25])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "glare":
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        g = 70 * np.exp(-(((xx - w * 0.7) ** 2 + (yy - h * 0.3) ** 2) / (2 * (w * 0.25) ** 2)))
        return np.clip(img.astype(np.float32) + g[..., None], 0, 255).astype(np.uint8)
    return img


DEGRADATIONS = ["blur", "dark", "noise", "jpeg", "glare"]
