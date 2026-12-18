"""
Common interfaces. Under label shift, every method (native or obtained through a reduction)
operates on posterior probabilities only: it is fitted on the validation posteriors `P` (n, K)
with labels `y`, and then applied to the posteriors of a test sample.

Safe assumptions (satisfied by design, see interconnections/data.py): classes are 0..K-1, every class is
present in validation, predicted there by the classifier, and has positive recall.
"""
from abc import ABC, abstractmethod
import numpy as np
from sklearn.base import BaseEstimator


class Calibrator(ABC):
    def fit(self, P, y):
        return self

    @abstractmethod
    def calibrate(self, P) -> np.ndarray:
        """returns calibrated posteriors (n, K)"""


class Quantifier(ABC):
    def fit(self, P, y):
        return self

    @abstractmethod
    def quantify(self, P) -> np.ndarray:
        """returns a prevalence vector (K,)"""


class AccuracyPredictor(ABC):
    def fit(self, P, y):
        return self

    @abstractmethod
    def predict(self, P) -> float:
        """returns the predicted accuracy of the argmax classifier on the sample"""


class IdentityClassifier(BaseEstimator):
    """A fitted 'classifier' whose inputs are its own posteriors (lets QuaPy methods run on posteriors)."""

    def __init__(self, n_classes):
        self.n_classes = n_classes
        self.classes_ = np.arange(n_classes)

    def fit(self, X, y):
        return self

    def predict_proba(self, P):
        return P

    def predict(self, P):
        return P.argmax(axis=1)


def onehot(y, n_classes):
    return np.eye(n_classes)[y]


def prevalence(y, n_classes):
    return np.bincount(y, minlength=n_classes) / len(y)


def recalls(P, y):
    """r_k = P(Y_hat = k | Y = k), estimated on (P, y)"""
    K = P.shape[1]
    y_hat = P.argmax(axis=1)
    return np.asarray([(y_hat[y == k] == k).mean() for k in range(K)])


def to_simplex(p):
    """generic post-processing of finite-sample prevalence estimates: clip and renormalize"""
    p = np.clip(p, 0, None)
    return p / p.sum() if p.sum() > 0 else np.full_like(p, 1 / len(p))
