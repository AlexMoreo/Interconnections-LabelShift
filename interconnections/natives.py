"""
Native methods for each task, all operating on posteriors.
"""
import numpy as np
import torch
from abstention.calibration import TempScaling
from quapy.data import LabelledCollection
from quapy.method.aggregative import AggregativeCrispQuantifier, EMQ
from quapy.protocol import UPP
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix

from interconnections.base import *


# ----------------------------------------------------------------------
# calibration
# ----------------------------------------------------------------------

class Uncalibrated(Calibrator):
    def calibrate(self, P):
        return P


class TemperatureScaling(Calibrator):
    """TS (bias=False) or BCTS (bias=True), as implemented in the abstention package"""

    def __init__(self, bias=True):
        self.bias = bias

    def fit(self, P, y):
        ts = TempScaling(bias_positions='all') if self.bias else TempScaling()
        self.fn = ts(P, onehot(y, P.shape[1]), posterior_supplied=True)
        return self

    def calibrate(self, P):
        return self.fn(P)


class LasCal(Calibrator):
    """Label-shift calibration (Popordanoska et al., 2024); transductive: uses the target sample"""

    def fit(self, P, y):
        self.Zsrc = torch.log(torch.from_numpy(P))
        self.ysrc = torch.from_numpy(y)
        return self

    def calibrate(self, P):
        from lascal import Calibrator as LasCalibrator
        out = LasCalibrator(experiment_path=None, verbose=False, covariate=False).calibrate(
            method_name='lascal',
            source_agg={'y_logits': self.Zsrc, 'y_true': self.ysrc},
            target_agg={'y_logits': torch.log(torch.from_numpy(P)), 'y_true': None},
            train_agg=None,
        )
        return out['target']['y_logits'].softmax(-1).numpy()


class LSBinning(Calibrator):
    """
    Label-shift binning (Podkopaev & Ramdas, 2021, Eq. 17), class-wise multiclass instantiation (ours): for each
    class k, uniform-mass bins on h_k(x) fitted on validation, each storing the source class-frequency vector; at
    test time the vector of the bin is reweighted by w = pi^Q / pi^P (BBSE-soft) and renormalised, its k-th
    component is kept, and the K class-wise values are renormalised.
    The number of bins is chosen on validation by leave-one-out Brier score (closed form: removing a point from its
    bin only changes the frequencies of that bin; the edges are kept fixed), unless `nbins` is given. Brier rather than
    NLL (as in Cal(KDE)) since bin frequencies are often exactly 0
    """
    GRID = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300]

    def __init__(self, quantifier: Quantifier, nbins=None):
        self.q = quantifier
        self.nbins = nbins

    @staticmethod
    def _binning(P, Y, nbins):
        """per class: inner edges, bin index of each point, class counts per bin (bins, K)"""
        out = []
        for k in range(P.shape[1]):
            # inner edges at data points ('lower'), so every bin [e_{m-1}, e_m) holds its left edge; the first bin is
            # non-empty since edges equal to the minimum are dropped
            edges = np.unique(np.quantile(P[:, k], np.linspace(0, 1, nbins + 1)[1:-1], method='lower'))
            edges = edges[edges > P[:, k].min()]
            bins = np.digitize(P[:, k], edges)
            counts = np.vstack([Y[bins == m].sum(axis=0) for m in range(len(edges) + 1)])
            out.append((edges, bins, counts))
        return out

    def _loo_brier(self, P, y, Y, nbins):
        K = P.shape[1]
        out = np.empty_like(P)
        for k, (_, bins, counts) in enumerate(self._binning(P, Y, nbins)):
            n_m = counts[bins].sum(axis=1)
            if (n_m < 2).any():
                return np.inf
            out[:, k] = (counts[bins, k] - Y[:, k]) / (n_m - 1)  # LOO frequency of class k in the point's bin (w=1)
        out = (out + 1e-12) / (out + 1e-12).sum(axis=1, keepdims=True)
        return np.mean(np.sum((out - Y) ** 2, axis=1))

    def fit(self, P, y):
        K = P.shape[1]
        self.q.fit(P, y)
        self.pi_src = prevalence(y, K)
        Y = onehot(y, K)
        if self.nbins is None:
            self.nbins_ = self.GRID[int(np.argmin([self._loo_brier(P, y, Y, b) for b in self.GRID]))]
        else:
            self.nbins_ = self.nbins
        self.edges, self.freqs = [], []
        for edges, _, counts in self._binning(P, Y, self.nbins_):
            self.edges.append(edges)
            self.freqs.append(counts / counts.sum(axis=1, keepdims=True))  # (bins, K)
        return self

    def calibrate(self, P):
        w = np.maximum(self.q.quantify(P), 1e-8) / self.pi_src  # positive priors (safe assumption, enforced)
        out = np.empty_like(P)
        for k in range(P.shape[1]):
            F = self.freqs[k][np.digitize(P[:, k], self.edges[k])] * w  # reweighted bin frequencies, (n, K)
            out[:, k] = F[:, k] / F.sum(axis=1)
        return out / out.sum(axis=1, keepdims=True)


class Memoized(Calibrator):
    """
    Caches the outputs of a (deterministic) calibrator, keyed by the calibrator name and the content of
    the fit and test posteriors, so that native and reduced methods sharing the same calibrator on the
    same sample (e.g., LasCal, LasCal>Quant, LasCal>CAP) compute it only once. Call `clear()` between setups.
    """
    _cache = {}

    def __init__(self, name, calibrator):
        self.name = name
        self.cal = calibrator

    @staticmethod
    def _digest(a):
        import hashlib
        return hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=16).hexdigest()

    @classmethod
    def clear(cls):
        cls._cache.clear()

    def fit(self, P, y):
        self.fit_key = (self.name, self._digest(P), self._digest(y))
        self.cal.fit(P, y)
        return self

    def calibrate(self, P):
        key = self.fit_key + (self._digest(P),)
        if key not in self._cache:
            self._cache[key] = self.cal.calibrate(P)
        return self._cache[key]


# ----------------------------------------------------------------------
# quantification
# ----------------------------------------------------------------------

class QuaPyQuantifier(Quantifier):
    """Wraps a QuaPy aggregative quantifier so that it is fitted and applied on posteriors"""

    def __init__(self, q_cls, **kwargs):
        self.q_cls = q_cls
        self.kwargs = kwargs

    def fit(self, P, y):
        K = P.shape[1]
        self.q = self.q_cls(classifier=IdentityClassifier(K), fit_classifier=False, **self.kwargs)
        self.crisp = isinstance(self.q, AggregativeCrispQuantifier)
        self.q.aggregation_fit(self._preds(P), y)
        if isinstance(self.q, EMQ) and self.q.exact_train_prev:
            self.q.train_prevalence = prevalence(y, K)
        return self

    def _preds(self, P):
        return P.argmax(axis=1) if self.crisp else P

    def quantify(self, P):
        return self.q.aggregate(self._preds(P))


class MLPE(Quantifier):
    """QuaPy's Maximum Likelihood Prevalence Estimation: always returns the source (validation) prevalence, i.e., the
    quantifier that assumes no shift (trivial baseline)"""

    def fit(self, P, y):
        from quapy.method.non_aggregative import MaximumLikelihoodPrevalenceEstimation
        self.q = MaximumLikelihoodPrevalenceEstimation().fit(P, y)
        assert len(self.q.estimated_prevalence) == P.shape[1], 'all classes must be present in validation'
        return self

    def quantify(self, P):
        return self.q.predict(P)


def loo_gaussian_bandwidth(P, y, grid):
    """
    bandwidth of the class-conditional Gaussian KDEs of KDEy (on the raw posteriors, as in QuaPy) maximising the
    leave-one-out log-likelihood of the validation posteriors under the density of their own class. The posteriors lie
    on the (K-1)-dimensional simplex, so the normalising constant is that of a (K-1)-dimensional Gaussian (a
    K-dimensional one adds a factor h^(-1/2) common to all classes, which KDEy's estimate ignores but the selection
    would not)
    """
    from scipy.special import logsumexp
    d = P.shape[1] - 1
    D2 = [((P[y == k][:, None, :] - P[y == k][None, :, :]) ** 2).sum(-1) for k in np.unique(y)]
    for M in D2:
        np.fill_diagonal(M, np.inf)
    ll = []
    for h in grid:
        tot = sum((logsumexp(-M / (2 * h ** 2), axis=1) - np.log(len(M) - 1)).sum() for M in D2)
        ll.append(tot / len(y) - d / 2 * np.log(2 * np.pi * h ** 2))
    return grid[int(np.argmax(ll))]


class KDEyLOO(QuaPyQuantifier):
    """KDEy (Gaussian kernel, as KDEyML) with the bandwidth chosen on validation by leave-one-out likelihood"""
    GRID = np.logspace(-3, 0, 13)

    def __init__(self):
        from quapy.method.aggregative import KDEyML
        super().__init__(KDEyML)

    def fit(self, P, y):
        self.bandwidth_ = loo_gaussian_bandwidth(P, y, self.GRID)
        self.kwargs = {'bandwidth': self.bandwidth_}
        return super().fit(P, y)



class KDEyGS(QuaPyQuantifier):
    """
    KDEy (Gaussian kernel, as KDEyML) with the bandwidth chosen by QuaPy's GridSearchQ on quantification error: the
    validation set is split (stratified, 50/50) into a part used to fit KDEy and a part from which UPP samples of the
    test sample size are drawn; the bandwidth with the lowest MAE is then refitted on the whole validation set
    """
    GRID = np.logspace(-3, 0, 13)

    def __init__(self, sample_size, repeats=100, random_state=0):
        from quapy.method.aggregative import KDEyML
        super().__init__(KDEyML)
        self.sample_size, self.repeats, self.random_state = sample_size, repeats, random_state

    _selected = {}  # bandwidth per validation set (the five KDEy(GS)-based methods of a setup select it once)

    def fit(self, P, y):
        import hashlib
        key = (hashlib.sha1(P.tobytes()).hexdigest(), self.sample_size, self.repeats, self.random_state)
        if key not in KDEyGS._selected:
            KDEyGS._selected[key] = self._select(P, y)
        self.bandwidth_ = KDEyGS._selected[key]
        self.kwargs = {'bandwidth': self.bandwidth_}
        return super().fit(P, y)  # refit on the whole validation set with the selected bandwidth

    def _select(self, P, y):
        from quapy.method.aggregative import KDEyML
        from quapy.model_selection import GridSearchQ
        from sklearn.model_selection import train_test_split
        K = P.shape[1]
        P_fit, P_sel, y_fit, y_sel = train_test_split(P, y, test_size=0.5, stratify=y, random_state=self.random_state)
        protocol = UPP(LabelledCollection(P_sel, y_sel, classes=np.arange(K)), sample_size=self.sample_size,
                       repeats=self.repeats, random_state=self.random_state)
        gs = GridSearchQ(KDEyML(classifier=IdentityClassifier(K), fit_classifier=False),
                         param_grid={'bandwidth': list(self.GRID)}, protocol=protocol, error='mae', refit=False)
        gs.fit(P_fit, y_fit)
        return gs.best_params_['bandwidth']


# ----------------------------------------------------------------------
# classifier accuracy prediction
# ----------------------------------------------------------------------

class NaiveCAP(AccuracyPredictor):
    """validation accuracy (ignores the shift)"""

    def fit(self, P, y):
        self.acc = (P.argmax(axis=1) == y).mean()
        return self

    def predict(self, P):
        return self.acc


class AC(AccuracyPredictor):
    """Average Confidence (Hendrycks & Gimpel, 2017): mean max-probability of the uncalibrated classifier"""

    def fit(self, P, y):
        return self

    def predict(self, P):
        return P.max(axis=1).mean()


def _labels_from_prior(prior, n):
    """n labels distributed according to `prior` (largest-remainder rounding; deterministic)"""
    counts = np.floor(prior * n).astype(int)
    rest = n - counts.sum()
    counts[np.argsort(-(prior * n - counts))[:rest]] += 1
    return np.repeat(np.arange(len(prior)), counts)


def _ot_costs(labels, P, half):
    """per-instance costs of the optimal transport between one-hot labels and posteriors (L1 ground cost)"""
    import ot
    from scipy.spatial.distance import cdist
    n = len(P)
    M = cdist(np.eye(P.shape[1])[labels], P, 'cityblock') / (2 if half else 1)
    Pi = ot.emd(np.asarray([]), np.asarray([]), M, numItermax=int(1e8))
    return (Pi * n * M).sum(axis=1)


class COT(AccuracyPredictor):
    """
    Confidence Optimal Transport (Lu et al., 2023): estimated error = cost of transporting the target posteriors
    onto one-hot labels distributed as the *source* prior (implicitly assumes no label shift). Ported from
    https://github.com/lorenzovolpi/cap-ml (src/cap/models/direct.py), with deterministic pseudo-labels
    """

    def fit(self, P, y):
        self.prior = prevalence(y, P.shape[1])
        return self

    def predict(self, P):
        return 1 - _ot_costs(_labels_from_prior(self.prior, len(P)), P, half=True).mean()


class COTT(COT):
    """COT with thresholding (Lu et al., 2023): fraction of per-instance transport costs above a threshold
    fitted on validation (as ATC); ported from the same repository"""

    def fit(self, P, y):
        super().fit(P, y)
        costs = -_ot_costs(y, P, half=False)
        n_incorrect = (P.argmax(axis=1) != y).sum()
        self.t = np.sort(costs)[n_incorrect - 1] if n_incorrect > 0 else -np.inf
        return self

    def predict(self, P):
        costs = -_ot_costs(_labels_from_prior(self.prior, len(P)), P, half=False)
        return 1 - (costs < self.t).mean()


class QCOT(COT):
    """
    Q-COT (Volpi et al., cap-ml, src/cap/models/direct.py, class Q_COT): COT with the pseudo-labels distributed as the
    target prior estimated by a quantifier, instead of the source prior (the label-shift variant of COT)
    """

    def __init__(self, quantifier: Quantifier):
        self.q = quantifier

    def fit(self, P, y):
        self.q.fit(P, y)
        return self

    def predict(self, P):
        return 1 - _ot_costs(_labels_from_prior(self.q.quantify(P), len(P)), P, half=True).mean()


class QCOTT(COTT):
    """Q-COTT: COTT with pseudo-labels distributed as the target prior estimated by a quantifier (the idea of Q-COT
    applied to COTT; not in cap-ml). Reported as the native label-shift variant of COTT"""

    def __init__(self, quantifier: Quantifier):
        self.q = quantifier

    def fit(self, P, y):
        self.q.fit(P, y)
        return super().fit(P, y)

    def errors(self, P):
        """per-instance predicted errors: transport cost above the validation threshold"""
        return -_ot_costs(_labels_from_prior(self.q.quantify(P), len(P)), P, half=False) < self.t

    def predict(self, P):
        return 1 - self.errors(P).mean()

    def regional_accuracies(self, P):
        """per decision region k: fraction of its instances not flagged as errors (used by CAP->X)"""
        e, y_hat, K = self.errors(P), P.argmax(axis=1), P.shape[1]
        phi = np.bincount(y_hat, minlength=K) / len(P)
        return np.asarray([1 - e[y_hat == k].mean() if phi[k] > 0 else 0. for k in range(K)]), phi


class OLEAP(AccuracyPredictor):
    """
    Over-constrained LEAP (Volpi, Moreo, Sebastiani), ported from https://github.com/lorenzovolpi/LEAP
    (leap/models/cont_table.py, OverConstrainedEquationsCAP). It estimates the target contingency table x (K x K, sums
    to 1) as the least-squares solution on the simplex of all the label-shift equations: class-conditional rates
    x_ij / sum_l x_il equal to the validation ones; column sums equal to the observed predicted-label proportions;
    row sums equal to the quantifier's estimate. Accuracy = trace(x)
    """

    def __init__(self, quantifier: Quantifier):
        self.q = quantifier

    def fit(self, P, y):
        K = P.shape[1]
        self.q.fit(P, y)
        R = confusion_matrix(y, P.argmax(axis=1), labels=np.arange(K)).astype(float)
        R /= R.sum(axis=1, keepdims=True)
        I = np.arange(K * K).reshape(K, K)
        ratios = np.zeros((K * K, K * K))
        for i in range(K):
            for j in range(K):
                ratios[I[i, j], I[i]] = -R[i, j]
                ratios[I[i, j], I[i, j]] += 1
        cols = np.zeros((K, K * K))
        rows = np.zeros((K, K * K))
        for k in range(K):
            cols[k, I[:, k]] = 1
            rows[k, I[k]] = 1
        self.A = np.vstack([np.ones((1, K * K)), ratios, cols, rows])
        return self

    def table(self, P):
        """estimated target contingency table x[i, j] = Q(Y=i, Yhat=j)"""
        import cvxpy as cp
        K = P.shape[1]
        b = np.concatenate([[1.], np.zeros(K * K), np.bincount(P.argmax(axis=1), minlength=K) / len(P),
                            self.q.quantify(P)])
        x = cp.Variable(K * K)
        cp.Problem(cp.Minimize(0.5 * cp.sum_squares(self.A @ x - b)), [x >= 0, x <= 1, cp.sum(x) == 1]).solve(
            solver=cp.OSQP)
        return x.value.reshape(K, K)

    def predict(self, P):
        return float(np.trace(self.table(P)))

    def regional_accuracies(self, P):
        """per decision region k, read from the estimated table: a_k = x_kk / sum_i x_ik (used by CAP->X)"""
        x = self.table(P)
        phi = np.bincount(P.argmax(axis=1), minlength=P.shape[1]) / len(P)
        return np.diag(x) / x.sum(axis=0), phi


class ATC(AccuracyPredictor):
    """Average Thresholded Confidence (Garg et al., 2022), max-confidence score"""

    def fit(self, P, y):
        acc = (P.argmax(axis=1) == y).mean()
        # threshold such that the fraction of validation scores above it equals the validation accuracy
        self.t = np.quantile(P.max(axis=1), 1 - acc)
        return self

    def predict(self, P):
        return (P.max(axis=1) >= self.t).mean()


class DoC(AccuracyPredictor):
    """
    Difference of Confidences (Guillory et al., 2021): linear regression of the accuracy drop on the confidence drop,
    fitted on UPP samples drawn from validation (500, as in our previous work).
    The same samples also fit one regression per decision region k, on the slice of each sample predicted as k: the
    training region bags are thus generated as the test ones (global label shift, then slicing), with realistic sizes
    and accuracies. These regional accuracies are used by the stratified CAP->X reductions (via CAP2QuantGlobal),
    replacing one DoC copy per region fitted on UPP over the region's own validation subset, whose within-region
    prevalences (uniform over the K classes, accuracy ~1/K) are unlike those of real region bags.
    """

    def __init__(self, sample_size, repeats=500, random_state=0):
        self.sample_size = sample_size
        self.repeats = repeats
        self.random_state = random_state

    def fit(self, P, y):
        K = P.shape[1]
        conf, y_hat = P.max(axis=1), P.argmax(axis=1)
        self.val_mc, self.val_acc = conf.mean(), (y_hat == y).mean()
        self.reg_mc = np.asarray([conf[y_hat == k].mean() for k in range(K)])  # safe: every class is predicted
        self.reg_acc = np.asarray([(y[y_hat == k] == k).mean() for k in range(K)])
        val = LabelledCollection(P, y, classes=np.arange(K))
        upp = UPP(val, sample_size=self.sample_size, repeats=self.repeats,
                  random_state=self.random_state, return_type='index')
        dconf, dacc = [], []
        rconf, racc = [[] for _ in range(K)], [[] for _ in range(K)]
        for idx in upp():
            cs, ys, yhs = conf[idx], y[idx], y_hat[idx]
            dconf.append(cs.mean() - self.val_mc)
            dacc.append(self.val_acc - (yhs == ys).mean())
            for k in range(K):
                m = yhs == k
                if m.any():
                    rconf[k].append(cs[m].mean() - self.reg_mc[k])
                    racc[k].append(self.reg_acc[k] - (ys[m] == k).mean())
        self.reg = LinearRegression().fit(np.asarray(dconf).reshape(-1, 1), dacc)
        self.regs = [LinearRegression().fit(np.asarray(rconf[k]).reshape(-1, 1), racc[k]) for k in range(K)]
        return self

    def predict(self, P):
        dconf = P.max(axis=1).mean() - self.val_mc
        acc = self.val_acc - self.reg.predict([[dconf]])[0]
        return float(np.clip(acc, 0, 1))

    def regional_accuracies(self, P):
        """predicted accuracy a_k within each decision region, and the fraction phi_k of the sample in it"""
        K = P.shape[1]
        conf, y_hat = P.max(axis=1), P.argmax(axis=1)
        phi = np.bincount(y_hat, minlength=K) / len(P)
        a = np.zeros(K)
        for k in np.flatnonzero(phi):
            dconf = conf[y_hat == k].mean() - self.reg_mc[k]
            a[k] = np.clip(self.reg_acc[k] - self.regs[k].predict([[dconf]])[0], 0, 1)
        return a, phi
