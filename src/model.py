"""Cell classifier with (1) isotonic calibration, (2) a recall-first operating threshold,
(3) split-conformal prediction so uncertain cells are sent to a human instead of guessed."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression


class ScreeningModel:
    def __init__(self, alpha=0.10, recall_target=0.95, seed=0, clf=None):
        self.alpha, self.recall_target = alpha, recall_target
        self.clf = clf if clf is not None else HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=300, random_state=seed)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.qhat = 1.0
        self.threshold = 0.5

    def fit(self, X, y, X_iso, y_iso, X_conf, y_conf, refit=True):
        if refit:
            self.clf.fit(X, y)
        self.iso.fit(self.clf.predict_proba(X_iso)[:, 1], y_iso)
        p = self.proba(X_conf)
        # recall-first threshold: the highest cutoff that still catches >= recall_target of infected cells
        pos = np.sort(p[y_conf == 1])
        k = int(np.floor((1 - self.recall_target) * len(pos)))
        self.threshold = float(max(min(pos[k] if len(pos) else 0.5, 0.5), 1e-3))
        # split-conformal: nonconformity = 1 - p(true class)
        pt = np.where(y_conf == 1, p, 1 - p)
        n = len(pt)
        q = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.qhat = float(np.quantile(1 - pt, q, method="higher"))
        return self

    def proba(self, X):
        return self.iso.predict(self.clf.predict_proba(X)[:, 1])

    def decide(self, p):
        """-> array of 'infected' | 'healthy' | 'uncertain' using conformal sets, then the recall-first threshold."""
        out = []
        for pi in np.atleast_1d(p):
            in1, in0 = (1 - pi) <= self.qhat, pi <= self.qhat
            if in1 and not in0:
                out.append("infected")
            elif in0 and not in1:
                out.append("healthy")
            else:
                out.append("uncertain")
        return np.array(out)

    def conformal_coverage(self, X, y):
        p = self.proba(X)
        dec = self.decide(p)
        covered = np.where(dec == "uncertain", True, np.where(dec == "infected", y == 1, y == 0))
        return float(covered.mean()), float((dec == "uncertain").mean())


def expected_calibration_error(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece, n = 0.0, len(p)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            ece += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(ece)
