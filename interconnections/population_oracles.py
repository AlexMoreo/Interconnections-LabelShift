"""
Exact, population-level test bed for the multiclass reductions among calibration,
quantification, and classifier accuracy prediction (CAP).

The classifier h is represented through the random variable S = h(X) of its score
vectors. We assume S takes finitely many values (``atoms'') s_1, ..., s_M in the
simplex. A population is fully described by

    - atoms:  (M, K) array, the score vectors s_m (rows in the simplex)
    - cond:   (K, M) array, cond[k, m] = P(S = s_m | Y = k)   (rows sum to 1)
    - prior:  (K,)   array, prior[k]   = P(Y = k)

so that P(Y = k, S = s_m) = prior[k] * cond[k, m]. Every oracle can then be computed
exactly (no sampling), and every reduction lemma verified up to floating-point precision.

Label shift (LS) between a source P and a target Q holds iff both share the same `cond`
and differ only in `prior`.

Safe assumptions (checked at construction): priors and class-conditional laws are
strictly positive. Hence every atom has positive probability, every decision region
is non-empty with positive recall, and all quantities in the lemmas are well defined.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class DiscretePopulation:
    atoms: np.ndarray   # (M, K)
    cond: np.ndarray    # (K, M)
    prior: np.ndarray   # (K,)

    def __post_init__(self):
        M, K = self.atoms.shape
        assert self.cond.shape == (K, M) and self.prior.shape == (K,)
        assert np.allclose(self.atoms.sum(axis=1), 1)
        assert np.allclose(self.cond.sum(axis=1), 1) and (self.cond > 0).all()
        assert np.isclose(self.prior.sum(), 1) and (self.prior > 0).all()
        assert len(np.unique(self.atoms.argmax(axis=1))) == K, 'every class must be predicted somewhere'

    @property
    def n_classes(self):
        return self.atoms.shape[1]

    @property
    def joint(self):
        """(K, M): P(Y = k, S = s_m)"""
        return self.prior[:, None] * self.cond

    @property
    def marginal(self):
        """(M,): P(S = s_m)"""
        return self.joint.sum(axis=0)

    @property
    def y_hat(self):
        """(M,): crisp (argmax) prediction of each atom"""
        return self.atoms.argmax(axis=1)

    def prediction_prevalence(self):
        """(K,): phi_k = P(Y_hat = k)"""
        return np.bincount(self.y_hat, weights=self.marginal, minlength=self.n_classes)

    def recalls(self):
        """(K,): r_k = P(Y_hat = k | Y = k)"""
        return np.asarray([self.cond[k, self.y_hat == k].sum() for k in range(self.n_classes)])

    def expectation(self, values):
        """E[g(S)] for values[m] = g(s_m)"""
        return self.marginal @ values

    # ---------------- oracles ----------------
    def calibration_oracle(self):
        """(M, K): E[e_Y | S = s_m]"""
        return (self.joint / self.marginal).T

    def quantification_oracle(self):
        """(K,): class prevalence vector"""
        return self.prior.copy()

    def accuracy_oracle(self):
        """P(Y = Y_hat)"""
        return self.joint[self.y_hat, np.arange(len(self.y_hat))].sum()

    def stratified_accuracy_oracle(self):
        """(K,): a_k = P(Y = k | Y_hat = k)"""
        joint = self.joint
        diag = np.asarray([joint[k, self.y_hat == k].sum() for k in range(self.n_classes)])
        return diag / self.prediction_prevalence()

    def with_prior(self, prior):
        """the population obtained from this one via label shift"""
        return DiscretePopulation(atoms=self.atoms, cond=self.cond, prior=np.asarray(prior, dtype=float))


# ----------------------------------------------------------------------
# reductions (one function per lemma)
#   `target`: the unlabelled target population (only its score marginal is used)
#   `source`: the labelled source population (source-side information)
# ----------------------------------------------------------------------

def cal_to_quant(cal, target):
    """Cal -> Quant: pi^Q = E_Q[h_cal(X)]"""
    return target.expectation(cal)


def cal_to_acc(cal, target):
    """Cal -> CAP: A^Q = E_Q[h_cal_{Y_hat}(X)], Y_hat being the prediction of the uncalibrated h"""
    return target.expectation(cal[np.arange(len(cal)), target.y_hat])


def quant_to_cal_density(pi_q, source):
    """Quant -> Cal (density form): h_cal_k = pi_k f_k / sum_l pi_l f_l, f_k = d nu_k / d mu, mu = sum_k nu_k"""
    f = source.cond / source.cond.sum(axis=0)
    num = pi_q[:, None] * f
    return (num / num.sum(axis=0)).T


def quant_to_cal_prior_ratio(pi_q, source):
    """Quant -> Cal (prior-ratio form, Saerens et al. 2002): reweight the source calibration by pi^Q / pi^P"""
    w = source.calibration_oracle() * (pi_q / source.prior)
    return w / w.sum(axis=1, keepdims=True)


def quant_to_acc(pi_q, source):
    """Quant -> CAP: A^Q = sum_k pi^Q_k r^P_k"""
    return float(pi_q @ source.recalls())


def acc_to_quant(a_strat, phi_q, source):
    """stratified CAP -> Quant: pi^Q_k = a^Q_k phi^Q_k / r^P_k"""
    return a_strat * phi_q / source.recalls()


def acc_to_cal(a_strat, phi_q, source, quant_to_cal=quant_to_cal_density):
    """stratified CAP -> Cal: composition of CAP -> Quant and Quant -> Cal"""
    return quant_to_cal(acc_to_quant(a_strat, phi_q, source), source)


def binary_acc_to_quant(acc, source):
    """binary exception: pi_1 = (A - TNR) / (TPR - TNR), from a single global accuracy query"""
    tnr, tpr = source.recalls()
    pi1 = (acc - tnr) / (tpr - tnr)
    return np.asarray([1 - pi1, pi1])


# ----------------------------------------------------------------------
# random populations
# ----------------------------------------------------------------------

def random_population(n_classes, n_atoms, rng, prior=None):
    K = n_classes
    atoms = rng.dirichlet(np.ones(K), size=n_atoms - K)
    vertices = 0.5 * np.eye(K) + 0.5 * rng.dirichlet(np.ones(K), size=K)  # non-empty decision regions
    atoms = np.vstack([atoms, vertices])
    if prior is None:
        prior = rng.dirichlet(np.ones(K))
    return DiscretePopulation(atoms=atoms, cond=random_cond(atoms, rng), prior=np.asarray(prior, dtype=float))


def random_cond(atoms, rng):
    """class k puts more mass on atoms with large k-th score (h is informative, but not calibrated)"""
    cond = rng.gamma(1.0, size=atoms.shape[::-1]) * np.exp(3 * atoms.T) + 1e-6
    return cond / cond.sum(axis=1, keepdims=True)


def null_direction(r, rng):
    """unit vector d with sum(d) = 0 and d @ r = 0 (exists for K >= 3)"""
    _, _, Vt = np.linalg.svd(np.vstack([np.ones(len(r)), r]))
    d = rng.standard_normal(len(r) - 2) @ Vt[2:]
    return d / np.linalg.norm(d)
