"""Glue so the gradient-boosting model (hand-made features) and the CNN (raw pixels) can share one
feature matrix X = [features | resized crop pixels] and one calibration/conformal layer."""
import numpy as np


class Cols:
    """Use only columns a:b of X for the wrapped classifier."""
    def __init__(self, clf, a, b=None):
        self.clf, self.a, self.b = clf, a, b

    def fit(self, X, y):
        self.clf.fit(X[:, self.a:self.b], y)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(X[:, self.a:self.b])


class Blend:
    """Average the probabilities of several classifiers."""
    def __init__(self, parts):
        self.parts = parts

    def fit(self, X, y):
        for p in self.parts:
            p.fit(X, y)
        return self

    def predict_proba(self, X):
        return np.mean([p.predict_proba(X) for p in self.parts], axis=0)
