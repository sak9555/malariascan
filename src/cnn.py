"""A small convolutional neural network written in plain NumPy (no PyTorch needed), so it runs and is
testable anywhere. Architecture (input: 40x40 RGB cell crop, pixels outside the segmented cell blanked):

    conv3x3(3->8)+ReLU -> maxpool2 -> conv3x3(8->16)+ReLU -> maxpool2 -> conv3x3(16->32)+ReLU
    -> global average pool -> dense(32->1) -> sigmoid

Because the last step before the dense layer is a global average pool, the network gives a
class-activation map (Grad-CAM for this architecture): which part of the cell made it say "infected".
Backpropagation is hand-written and checked against numeric gradients in tests/test_cnn.py.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SIZE = 40


# ---------- layers ----------
def _cols(x, k=3):
    """x: (N,C,H,W) -> (N*H*W, C*k*k) patches with zero padding (same size output)."""
    p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    win = sliding_window_view(xp, (k, k), axis=(2, 3))            # N,C,H,W,k,k
    n, c, h, w = x.shape
    return win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * k * k)


def _fold(dcols, shape, k=3):
    """Inverse of _cols for gradients: scatter-add patches back to (N,C,H,W)."""
    n, c, h, w = shape
    p = k // 2
    d = dcols.reshape(n, h, w, c, k, k)
    dxp = np.zeros((n, c, h + 2 * p, w + 2 * p), dcols.dtype)
    for i in range(k):
        for j in range(k):
            dxp[:, :, i:i + h, j:j + w] += d[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, p:p + h, p:p + w]


def _pool(x):
    n, c, h, w = x.shape
    v = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
    return v.max(-1), v.argmax(-1)


def _unpool(dout, idx, shape):
    n, c, h, w = shape
    d = np.zeros((n, c, h // 2, w // 2, 4), dout.dtype)
    np.put_along_axis(d, idx[..., None], dout[..., None], axis=-1)
    return d.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)


class CellCNN:
    def __init__(self, seed=0, widths=(8, 16, 32)):
        r = np.random.default_rng(seed)
        c0, c1, c2 = widths
        he = lambda fan_in, shape: (r.normal(0, np.sqrt(2.0 / fan_in), shape)).astype(np.float64)
        self.p = {
            "W1": he(27, (27, c0)), "b1": np.zeros(c0),
            "W2": he(9 * c0, (9 * c0, c1)), "b2": np.zeros(c1),
            "W3": he(9 * c1, (9 * c1, c2)), "b3": np.zeros(c2),
            "Wd": he(c2, (c2, 1)) * 0.5, "bd": np.zeros(1),
        }
        self.widths = widths
        self.mean = np.zeros(3)
        self.std = np.ones(3)

    # ----- forward / backward -----
    def forward(self, x, keep=False):
        p = self.p
        n = x.shape[0]
        c0, c1, c2 = self.widths
        cols1 = _cols(x)
        a1 = np.maximum(cols1 @ p["W1"] + p["b1"], 0).reshape(n, SIZE, SIZE, c0).transpose(0, 3, 1, 2)
        p1, i1 = _pool(a1)
        cols2 = _cols(p1)
        a2 = np.maximum(cols2 @ p["W2"] + p["b2"], 0).reshape(n, SIZE // 2, SIZE // 2, c1).transpose(0, 3, 1, 2)
        p2, i2 = _pool(a2)
        cols3 = _cols(p2)
        a3 = np.maximum(cols3 @ p["W3"] + p["b3"], 0).reshape(n, SIZE // 4, SIZE // 4, c2).transpose(0, 3, 1, 2)
        g = a3.mean((2, 3))
        z = (g @ p["Wd"] + p["bd"]).ravel()
        out = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        cache = (x, cols1, a1, i1, cols2, a2, i2, cols3, a3, p1, p2, g) if keep else None
        return out, z, cache

    def backward(self, cache, dz):
        """dz: gradient of loss w.r.t. logit z, shape (N,). Returns dict of parameter gradients."""
        x, cols1, a1, i1, cols2, a2, i2, cols3, a3, p1, p2, g = cache
        p = self.p
        n = x.shape[0]
        c0, c1, c2 = self.widths
        gr = {}
        dz = dz.reshape(-1, 1)
        gr["Wd"], gr["bd"] = g.T @ dz, dz.sum(0)
        dg = dz @ p["Wd"].T
        da3 = np.broadcast_to(dg[:, :, None, None] / float((SIZE // 4) ** 2), a3.shape) * (a3 > 0)
        d3 = da3.transpose(0, 2, 3, 1).reshape(-1, c2)
        gr["W3"], gr["b3"] = cols3.T @ d3, d3.sum(0)
        dp2 = _fold(d3 @ p["W3"].T, p2.shape)
        da2 = _unpool(dp2, i2, a2.shape) * (a2 > 0)
        d2 = da2.transpose(0, 2, 3, 1).reshape(-1, c1)
        gr["W2"], gr["b2"] = cols2.T @ d2, d2.sum(0)
        dp1 = _fold(d2 @ p["W2"].T, p1.shape)
        da1 = _unpool(dp1, i1, a1.shape) * (a1 > 0)
        d1 = da1.transpose(0, 2, 3, 1).reshape(-1, c0)
        gr["W1"], gr["b1"] = cols1.T @ d1, d1.sum(0)
        return gr

    # ----- data -----
    def prep(self, crops):
        """list/array of BGR uint8 crops (any size) -> normalised float tensor (N,3,32,32)."""
        import cv2
        a = np.stack([cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for c in crops]).astype(np.float64) / 255.0
        a = (a - self.mean) / self.std
        return a.transpose(0, 3, 1, 2)

    @staticmethod
    def augment(x, r):
        """cells have no 'up': random flips and 90-degree turns, plus small brightness/contrast jitter."""
        x = x.copy()
        for i in range(len(x)):
            if r.random() < 0.5: x[i] = x[i][:, :, ::-1]
            if r.random() < 0.5: x[i] = x[i][:, ::-1, :]
            x[i] = np.rot90(x[i], int(r.integers(0, 4)), axes=(1, 2))
        x *= r.uniform(0.9, 1.1, (len(x), 1, 1, 1))
        x += r.normal(0, 0.05, (len(x), 1, 1, 1))
        return x

    # ----- training -----
    def fit_crops(self, crops, y, epochs=14, batch=64, lr=3e-3, pos_weight=2.0, seed=0, verbose=False, val=None):
        r = np.random.default_rng(seed)
        arr = np.stack([__import__("cv2").resize(c, (SIZE, SIZE), interpolation=__import__("cv2").INTER_AREA) for c in crops]).astype(np.float64) / 255.0
        self.mean, self.std = arr.mean((0, 1, 2)), arr.std((0, 1, 2)) + 1e-6
        X = ((arr - self.mean) / self.std).transpose(0, 3, 1, 2)
        y = np.asarray(y, float)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        t, hist = 0, []
        for ep in range(epochs):
            order = r.permutation(len(X))
            cur_lr = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)))  # cosine decay
            tot = 0.0
            for s in range(0, len(X), batch):
                idx = order[s:s + batch]
                xb, yb = self.augment(X[idx], r), y[idx]
                out, z, cache = self.forward(xb, keep=True)
                w = np.where(yb == 1, pos_weight, 1.0)
                tot += float(-(w * (yb * np.log(out + 1e-9) + (1 - yb) * np.log(1 - out + 1e-9))).sum())
                gr = self.backward(cache, w * (out - yb) / len(idx))
                t += 1
                for k in self.p:
                    m[k] = 0.9 * m[k] + 0.1 * gr[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * gr[k] ** 2
                    self.p[k] -= cur_lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            hist.append(tot / len(X))
            if verbose:
                print(f"epoch {ep + 1}/{epochs}  loss {hist[-1]:.4f}", flush=True)
        self.history = hist
        return self

    def predict_crops(self, crops, batch=256):
        if len(crops) == 0:
            return np.zeros(0)
        X = self.prep(crops)
        return np.concatenate([self.forward(X[i:i + batch])[0] for i in range(0, len(X), batch)])

    # ----- explanation (Grad-CAM; exact class-activation map for a GAP network) -----
    def cam(self, crop):
        """-> (SIZE x SIZE map in 0..1 on the resized crop, probability). Bright = evidence for 'infected'."""
        X = self.prep([crop])
        out, z, cache = self.forward(X, keep=True)
        a3 = cache[8][0]                                   # (C,SIZE/4,SIZE/4) last conv activations
        w = self.p["Wd"][:, 0]                             # d logit / d pooled feature
        m = np.maximum((w[:, None, None] * a3).sum(0), 0)
        import cv2
        m = cv2.resize(m.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
        m = np.maximum(m, 0)
        return (m / m.max() if m.max() > 0 else m), float(out[0])


class CNNClassifier:
    """sklearn-style wrapper so the calibration + conformal layer in model.py can use the CNN directly.
    X is a flat float matrix of resized crops (N, SIZE*SIZE*3) in BGR 0-255 order (see crops_to_matrix)."""

    def __init__(self, **kw):
        self.kw = kw
        self.net = CellCNN(seed=kw.pop("seed", 0))

    @staticmethod
    def to_crops(X):
        return [row.reshape(SIZE, SIZE, 3).astype(np.uint8) for row in X]

    def fit(self, X, y):
        self.net.fit_crops(self.to_crops(X), y, **self.kw)
        return self

    def predict_proba(self, X):
        p = self.net.predict_crops(self.to_crops(X))
        return np.column_stack([1 - p, p])


def crops_to_matrix(crops):
    import cv2
    return np.stack([cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_AREA).reshape(-1) for c in crops]).astype(np.float32)


def masked(crop, mask):
    """Blank everything outside the segmented cell (neighbours and background) so the network can only
    use the cell itself. Outside pixels become mid-grey."""
    out = crop.copy()
    out[mask == 0] = 128
    return out
