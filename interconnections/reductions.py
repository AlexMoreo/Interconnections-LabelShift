"""
Finite-sample estimators derived from the population-level reductions.
Source-side quantities (recalls, source calibration, class-conditional densities) are estimated
on the validation set passed to `fit`.
"""
import numpy as np
from scipy.special import logsumexp, softmax

from interconnections.base import *
from interconnections.natives import TemperatureScaling


# ----------------------------------------------------------------------
# from calibration (no LS needed)
# ----------------------------------------------------------------------

class Cal2Quant(Quantifier):
    """pi = E[h_cal(X)]"""

    def __init__(self, calibrator: Calibrator):
        self.cal = calibrator

    def fit(self, P, y):
        self.cal.fit(P, y)
        return self

    def quantify(self, P):
        return self.cal.calibrate(P).mean(axis=0)


class Cal2CAP(AccuracyPredictor):
    """A = E[h_cal_{Y_hat}(X)], with Y_hat the prediction of the uncalibrated classifier"""

    def __init__(self, calibrator: Calibrator):
        self.cal = calibrator

    def fit(self, P, y):
        self.cal.fit(P, y)
        return self

    def predict(self, P):
        Pc = self.cal.calibrate(P)
        return Pc[np.arange(len(P)), P.argmax(axis=1)].mean()


# ----------------------------------------------------------------------
# from quantification (LS needed)
# ----------------------------------------------------------------------

class Quant2CAP(AccuracyPredictor):
    """A = sum_k pi_k r_k"""

    def __init__(self, quantifier: Quantifier):
        self.q = quantifier

    def fit(self, P, y):
        self.q.fit(P, y)
        self.r = recalls(P, y)
        return self

    def predict(self, P):
        return float(self.q.quantify(P) @ self.r)


class Quant2CalPriorRatio(Calibrator):
    """
    h_cal_k proportional to (pi^Q_k / pi^P_k) h_src_k, with h_src a source calibrator (BCTS by default)
    and pi^P the mean of the source-calibrated validation posteriors (Saerens et al., 2002)
    """

    def __init__(self, quantifier: Quantifier, source_calibrator_factory=TemperatureScaling):
        self.q = quantifier
        self.src_factory = source_calibrator_factory

    def fit(self, P, y):
        self.q.fit(P, y)
        self.src_cal = self.src_factory().fit(P, y)
        self.pi_src = self.src_cal.calibrate(P).mean(axis=0)
        return self

    def calibrate(self, P):
        pi_tgt = self.q.quantify(P)
        w = self.src_cal.calibrate(P) * (pi_tgt / self.pi_src)
        return w / w.sum(axis=1, keepdims=True)


class Quant2CalDensity(Calibrator):
    """
    h_cal_k(s) proportional to pi^Q_k f_k(s), with f_k the class-conditional KDE of the validation posteriors under the
    Dirichlet kernel Dir(s_i; s/b + 1) (Aitchison & Lauder, 1985; as in QuaPy/BayesianKDEy, bayes branch). With
    pi^Q = pi^P this is the Nadaraya-Watson calibration map of Popordanoska et al. (2022); the prior ratio adapts it
    to label shift. The normalising constant of the kernel depends only on the query s, so it cancels across classes.
    The bandwidth b is chosen by leave-one-out NLL on validation (no shift, no target labels)
    """
    GRID = np.logspace(-4, 0, 17)
    CHUNK = 2000  # rows of the kernel matrix computed at once (memory)

    def __init__(self, quantifier: Quantifier):
        self.q = quantifier

    def _log_dens(self, S, b, loo=False):
        """(n, K) class-conditional log-densities at the rows of S, up to an additive constant per row"""
        out = np.empty((len(S), self.K))
        for a in range(0, len(S), self.CHUNK):
            L = (S[a:a + self.CHUNK] / b) @ self.log_X.T
            if loo:  # S is the validation set itself: drop each point's own kernel
                L[np.arange(len(L)), np.arange(a, a + len(L))] = -np.inf
            for k in range(self.K):
                out[a:a + len(L), k] = logsumexp(L[:, self.y == k], axis=1) - np.log(self.n_k[k])
        return out

    def fit(self, P, y):
        self.q.fit(P, y)
        self.K = P.shape[1]
        self.log_X, self.y = np.log(P), y
        self.n_k = np.bincount(y, minlength=self.K)
        log_pi = np.log(self.n_k / len(y))
        nll = [-np.log(softmax(log_pi + self._log_dens(P, b, loo=True), axis=1)[np.arange(len(y)), y] + 1e-12).mean()
               for b in self.GRID]
        self.b = self.GRID[int(np.argmin(nll))]
        return self

    def calibrate(self, P):
        pi_tgt = np.maximum(self.q.quantify(P), 1e-12)  # positive priors (safe assumption)
        return softmax(np.log(pi_tgt) + self._log_dens(P, self.b), axis=1)


# ----------------------------------------------------------------------
# from (stratified) CAP (LS needed)
# ----------------------------------------------------------------------

class CAP2Quant(Quantifier):
    """pi_k = a_k phi_k / r_k, with a_k predicted by a dedicated CAP model for decision region k"""

    def __init__(self, cap_factory):
        self.factory = cap_factory

    def fit(self, P, y):
        y_hat = P.argmax(axis=1)
        self.caps = [self.factory().fit(P[y_hat == k], y[y_hat == k]) for k in range(P.shape[1])]
        self.r = recalls(P, y)
        return self

    def regional_accuracies(self, P):
        """predicted accuracy a_k within each decision region, and the fraction phi_k of the sample in it"""
        y_hat = P.argmax(axis=1)
        K = P.shape[1]
        phi = np.bincount(y_hat, minlength=K) / len(P)
        a = np.asarray([self.caps[k].predict(P[y_hat == k]) if phi[k] > 0 else 0. for k in range(K)])
        return a, phi

    def quantify(self, P):
        a, phi = self.regional_accuracies(P)
        return to_simplex(a * phi / self.r)


class CAP2QuantGlobal(CAP2Quant):
    """
    the stratified CAP->Quant for CAP methods that estimate the regional accuracies natively from one global model
    (O-LEAP: from its contingency table; Q-COTT: from its per-instance error flags), instead of one copy per region
    (ill-posed for them: within a region all predicted labels coincide, and some classes may be absent)
    """

    def fit(self, P, y):
        self.cap = self.factory().fit(P, y)
        self.r = recalls(P, y)
        return self

    def regional_accuracies(self, P):
        return self.cap.regional_accuracies(P)


def CAP2Cal(cap_factory, quant2cal=Quant2CalPriorRatio):
    """composition: stratified CAP -> Quant -> Cal"""
    return quant2cal(CAP2Quant(cap_factory))
