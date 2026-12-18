"""
Consistency checks of the finite-sample estimators on a synthetic multiclass problem.

    pytest test_estimators.py
"""
import numpy as np
import pytest
from quapy.method.aggregative import EMQ, PCC
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from interconnections.base import prevalence
from interconnections.data import smooth
from interconnections.methods import calibration_methods, quantification_methods, cap_methods, quantifiers
from interconnections.natives import Uncalibrated, QuaPyQuantifier, TemperatureScaling
from interconnections.reductions import *

K = 4
N = 100 * K


@pytest.fixture(scope='module')
def problem():
    X, y = make_classification(n_samples=6000, n_features=10, n_informative=6, n_classes=K,
                               n_clusters_per_class=1, random_state=0)
    Xtr, ytr, Xva, yva, Xte, yte = X[:2000], y[:2000], X[2000:4000], y[2000:4000], X[4000:], y[4000:]
    h = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    rng = np.random.default_rng(0)
    # a label-shifted test sample: resample the test set according to a random prevalence vector
    prev = rng.dirichlet(np.ones(K))
    idx = np.concatenate([rng.choice(np.flatnonzero(yte == k), size=int(round(p * N))) for k, p in enumerate(prev)])
    return smooth(h.predict_proba(Xva)), yva, smooth(h.predict_proba(Xte[idx])), yte[idx]


@pytest.mark.parametrize('registry', [calibration_methods, quantification_methods, cap_methods])
def test_all_methods_produce_valid_outputs(problem, registry):
    Pva, yva, Pte, yte = problem
    for name, factory in registry(N).items():
        m = factory().fit(Pva, yva)
        if registry is calibration_methods:
            out = m.calibrate(Pte)
            assert out.shape == Pte.shape and np.allclose(out.sum(axis=1), 1) and (out >= 0).all(), name
        elif registry is quantification_methods:
            out = m.quantify(Pte)
            assert out.shape == (K,) and np.isclose(out.sum(), 1) and (out >= -1e-9).all(), name
        else:
            out = m.predict(Pte)
            assert 0 <= out <= 1, name


def test_uncalibrated_to_quant_is_pcc(problem):
    Pva, yva, Pte, _ = problem
    pcc = QuaPyQuantifier(PCC).fit(Pva, yva).quantify(Pte)  # PCC is not in the pool: it coincides with Uncal->Quant
    assert np.allclose(Cal2Quant(Uncalibrated()).fit(Pva, yva).quantify(Pte), pcc)


def test_prior_ratio_of_emq_bcts_is_emq_bcts_posteriors(problem):
    # EMQ is a fixed point of alternating Cal->Quant and Quant->Cal (prior-ratio form): plugging EMQ's
    # priors into Quant2CalPriorRatio (with the same BCTS source calibrator) returns EMQ's posteriors
    Pva, yva, Pte, _ = problem
    src = TemperatureScaling(bias=True).fit(Pva, yva)
    pi_src = src.calibrate(Pva).mean(axis=0)
    priors, emq_posteriors = EMQ.EM(pi_src, src.calibrate(Pte), epsilon=1e-12)  # converged EM

    class EMPriors(Quantifier):
        def quantify(self, P):
            return priors

    reduced = Quant2CalPriorRatio(EMPriors(), source_calibrator_factory=lambda: TemperatureScaling(bias=True))
    assert np.allclose(reduced.fit(Pva, yva).calibrate(Pte), emq_posteriors, atol=1e-8)


def test_quant_to_cap_identity_on_the_sample(problem):
    # finite-sample identity: on any sample, accuracy = sum_k pi_k r_k with both quantities computed
    # on that very sample (the population identity, with the sample as the population)
    _, _, Pte, yte = problem

    class TruePrev(Quantifier):
        def quantify(self, P):
            return prevalence(yte, K)

    true_acc = (Pte.argmax(axis=1) == yte).mean()
    assert np.isclose(Quant2CAP(TruePrev()).fit(Pte, yte).predict(Pte), true_acc)
