"""
Exact verification of the population-level reductions (see interconnections/population_oracles.py).

    pytest test_population_reductions.py        # run the checks
    python test_population_reductions.py        # print a summary table (LS vs. no LS)

Under label shift (LS), every reduction must reproduce the corresponding oracle up to
floating-point error. Without LS, only the reductions *from* calibration remain valid.
"""

import numpy as np
import pytest

from interconnections.population_oracles import *

TOL = 1e-10
CLASSES = [2, 3, 5, 10]
SEEDS = range(20)
N_ATOMS = 60

LS_DEPENDENT = ['Quant->Cal (density)', 'Quant->Cal (prior ratio)', 'Quant->CAP',
                'CAP->Quant (stratified)', 'CAP->Cal (stratified)']


def reduction_errors(source, target):
    """
    Runs every reduction, feeding it the target oracle of the origin task plus the source-side
    information, and returns the max abs error w.r.t. the target oracle of the destination task.
    """
    cal_q = target.calibration_oracle()
    pi_q = target.quantification_oracle()
    acc_q = target.accuracy_oracle()
    a_q = target.stratified_accuracy_oracle()
    phi_q = target.prediction_prevalence()

    def err(x, y):
        return np.abs(np.asarray(x) - np.asarray(y)).max()

    errs = {
        'Cal->Quant': err(cal_to_quant(cal_q, target), pi_q),
        'Cal->CAP': err(cal_to_acc(cal_q, target), acc_q),
        'Quant->Cal (density)': err(quant_to_cal_density(pi_q, source), cal_q),
        'Quant->Cal (prior ratio)': err(quant_to_cal_prior_ratio(pi_q, source), cal_q),
        'Quant->CAP': err(quant_to_acc(pi_q, source), acc_q),
        'CAP->Quant (stratified)': err(acc_to_quant(a_q, phi_q, source), pi_q),
        'CAP->Cal (stratified)': err(acc_to_cal(a_q, phi_q, source), cal_q),
    }
    if source.n_classes == 2:
        errs['CAP->Quant (binary, global)'] = err(binary_acc_to_quant(acc_q, source), pi_q)
    return errs


def ls_pair(K, seed):
    rng = np.random.default_rng(seed)
    source = random_population(K, N_ATOMS, rng)
    return source, source.with_prior(rng.dirichlet(np.ones(K)))


def non_ls_pair(K, seed):
    rng = np.random.default_rng(seed)
    source = random_population(K, N_ATOMS, rng)
    # the class-conditional score laws change: no LS
    target = DiscretePopulation(atoms=source.atoms, cond=random_cond(source.atoms, rng), prior=rng.dirichlet(np.ones(K)))
    return source, target


@pytest.mark.parametrize('K', CLASSES)
@pytest.mark.parametrize('seed', SEEDS)
def test_reductions_exact_under_ls(K, seed):
    for name, e in reduction_errors(*ls_pair(K, seed)).items():
        assert e < TOL, f'{name}: error {e:.2e}'


@pytest.mark.parametrize('K', CLASSES)
@pytest.mark.parametrize('seed', SEEDS)
def test_without_ls_only_calibration_survives(K, seed):
    errs = reduction_errors(*non_ls_pair(K, seed))
    assert errs['Cal->Quant'] < TOL and errs['Cal->CAP'] < TOL
    for name in LS_DEPENDENT:
        assert errs[name] > 1e-4, f'{name} unexpectedly exact without LS ({errs[name]:.2e})'


@pytest.mark.parametrize('K', [3, 5, 10])
def test_global_cap_not_identifiable_multiclass(K):
    # two target priors with the same global accuracy but different prevalence vectors
    rng = np.random.default_rng(K)
    source = random_population(K, N_ATOMS, rng)
    pi = np.ones(K) / K
    d = null_direction(source.recalls(), rng)
    t = 0.5 * (1 / K) / np.abs(d).max()     # keeps pi + t*d strictly inside the simplex
    q1, q2 = source.with_prior(pi), source.with_prior(pi + t * d)
    assert abs(q1.accuracy_oracle() - q2.accuracy_oracle()) < TOL
    assert np.abs(q1.prior - q2.prior).max() > 1e-3
    # ... whereas the stratified accuracies tell them apart
    assert np.abs(q1.stratified_accuracy_oracle() - q2.stratified_accuracy_oracle()).max() > 1e-6


def summary(latex=False):
    import pandas as pd
    rows = []
    for K in CLASSES:
        for seed in SEEDS:
            for setting, pair in [('LS', ls_pair), ('no LS', non_ls_pair)]:
                for name, e in reduction_errors(*pair(K, seed)).items():
                    rows.append(dict(setting=setting, K=K, reduction=name, err=e))
    table = pd.DataFrame(rows).pivot_table(index='reduction', columns=['setting', 'K'], values='err', aggfunc='max')
    if latex:
        return table.to_latex(float_format='%.1e', na_rep='--')
    pd.set_option('display.float_format', '{:.1e}'.format)
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', None)
    print(f'Max absolute error w.r.t. the target oracle (over {len(SEEDS)} random populations)')
    print(table)


if __name__ == '__main__':
    summary()
