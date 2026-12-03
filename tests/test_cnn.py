import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.cnn import CellCNN, _cols, _fold, _pool, _unpool, SIZE


def test_gradients_match_numeric():
    """The hand-written backpropagation must agree with finite differences."""
    r = np.random.default_rng(0)
    net = CellCNN(seed=1, widths=(3, 4, 5))
    x = r.normal(0, 1, (3, 3, SIZE, SIZE))
    y = np.array([1.0, 0.0, 1.0])

    def loss():
        out, _, _ = net.forward(x)
        return float(-(y * np.log(out) + (1 - y) * np.log(1 - out)).sum() / len(y))

    out, z, cache = net.forward(x, keep=True)
    gr = net.backward(cache, (out - y) / len(y))
    worst = 0.0
    for name in ["W1", "b1", "W2", "W3", "b3", "Wd", "bd"]:
        flat = net.p[name].ravel()
        for i in r.choice(flat.size, size=min(4, flat.size), replace=False):
            old = flat[i]; eps = 1e-5
            flat[i] = old + eps; up = loss()
            flat[i] = old - eps; dn = loss()
            flat[i] = old
            num = (up - dn) / (2 * eps)
            ana = gr[name].ravel()[i]
            worst = max(worst, abs(num - ana) / max(1e-7, abs(num) + abs(ana)))
    assert worst < 1e-4, worst


def test_pool_unpool_and_fold_shapes():
    x = np.arange(2 * 3 * 8 * 8, dtype=float).reshape(2, 3, 8, 8)
    p, idx = _pool(x)
    assert p.shape == (2, 3, 4, 4) and np.allclose(p[0, 0, 0, 0], x[0, 0, :2, :2].max())
    assert _unpool(p, idx, x.shape).sum() == p.sum()
    assert _fold(_cols(x), x.shape).shape == x.shape


def test_learns_a_simple_pattern_and_cam_points_at_it():
    r = np.random.default_rng(2)
    n = 240
    imgs = (r.normal(200, 8, (n, SIZE, SIZE, 3))).clip(0, 255).astype(np.uint8)
    y = (np.arange(n) % 2).astype(int)
    spots = []
    for i in range(n):
        cx, cy = r.integers(8, SIZE - 8, 2)
        if y[i]:
            imgs[i, cy - 2:cy + 3, cx - 2:cx + 3] = (60, 30, 90)
        spots.append((cx, cy))
    net = CellCNN(seed=0).fit_crops(list(imgs), y, epochs=12, lr=4e-3)
    p = net.predict_crops(list(imgs))
    assert p[y == 1].mean() > 0.85 and p[y == 0].mean() < 0.15
    hit = 0
    pos = [i for i in range(n) if y[i]][:40]
    for i in pos:
        m, _ = net.cam(imgs[i])
        py, px = np.unravel_index(m.argmax(), m.shape)
        hit += abs(px - spots[i][0]) <= 6 and abs(py - spots[i][1]) <= 6
    assert hit / len(pos) > 0.6
