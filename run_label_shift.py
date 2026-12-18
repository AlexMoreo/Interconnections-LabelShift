"""
Runs all label-shift experiments (calibration, quantification, CAP; native and reduced methods).

    python run_label_shift.py                                   # everything
    python run_label_shift.py --datasets cmc --classifiers lr --repeats 5 --tasks cap

Results are cached per (task, method, dataset, classifier) in RESULTS_DIR; bump VERSION whenever a
change invalidates previous results.
"""
import os
for _v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(_v, '1')  # parallelism is across setups, one thread each

import argparse
import time
import warnings
from os.path import join

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from interconnections.data import REPEATS, SAMPLES_PER_CLASS, load_setup, setups
from interconnections.methods import TASKS
from interconnections.metrics import calibration_errors, quantification_errors, cap_errors
from interconnections.base import prevalence
from interconnections.natives import Memoized

VERSION = 'v2'  # v1: first pool of methods; v2: final pool, v1 results migrated by renaming
RESULTS_DIR = f'./results_mc/label_shift/{VERSION}'


def results_dir(repeats, samples_per_class=SAMPLES_PER_CLASS):
    """r{repeats} for the main experiments (n = 100K); r{repeats}_n{samples_per_class} for the sample-size study"""
    suffix = '' if samples_per_class == SAMPLES_PER_CLASS else f'_n{samples_per_class}'
    return join(RESULTS_DIR, f'r{repeats}{suffix}')


def evaluate(task, method, P, y, K, n):
    if task == 'calibration':
        return calibration_errors(method.calibrate(P), y, P)
    if task == 'quantification':
        estim = method.quantify(P)
        return {**quantification_errors(prevalence(y, K), estim, n), 'estim_prev': estim.tolist()}
    if task == 'cap':
        true_acc = (P.argmax(axis=1) == y).mean()
        estim = method.predict(P)
        return {**cap_errors(true_acc, estim), 'true_acc': true_acc, 'estim_acc': estim}
    if task == 'cap_region':
        # error of the per-region accuracy predictions, weighted by the size of the region in the sample
        a, phi = method.regional_accuracies(P)
        y_hat = P.argmax(axis=1)
        a_true = np.asarray([(y[y_hat == k] == k).mean() if phi[k] > 0 else 0. for k in range(K)])
        return {'ae': float(phi @ np.abs(a - a_true))}


def run_method(task, name, factory, setup):
    t0 = time.perf_counter()
    method = factory().fit(setup.P_val, setup.y_val)
    t_fit = time.perf_counter() - t0
    K, n = setup.n_classes, setup.sample_size
    rows = []
    for i, (P, y) in enumerate(setup.iter_samples()):
        true_prev = prevalence(y, K)
        t0 = time.perf_counter()
        ev = evaluate(task, method, P, y, K, n)  # includes the metric (negligible); memoized calibrators are timed once
        rows.append({'t_fit': t_fit, 't_pred': time.perf_counter() - t0,
            'task': task, 'method': name, 'dataset': setup.dataset, 'classifier': setup.classifier,
            'id': i, 'shift': np.abs(true_prev - setup.train_prev).mean(), 'true_prev': true_prev.tolist(),
            **ev,
        })
    return pd.DataFrame(rows)


def run_setup(dataset, cls, args):
    """runs every task and method on one (dataset, classifier); returns the violated assumptions, if any"""
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    setup = load_setup(dataset, cls, repeats=args.repeats, samples_per_class=args.samples_per_class)
    problems = setup.check_assumptions()
    if problems:
        return dataset, cls, problems
    Memoized.clear()
    for task in args.tasks:
        for name, factory in TASKS[task](setup.sample_size).items():
            if args.methods and name not in args.methods:
                continue
            path = join(results_dir(args.repeats, args.samples_per_class), task, f'{name}__{dataset}__{cls}.csv')
            if os.path.exists(path):
                continue
            try:
                df = run_method(task, name, factory, setup)
            except Exception as e:  # report and go on: a failing method must not stop the other setups
                print(f'FAILED {task} / {name} / {dataset} / {cls}: {type(e).__name__}: {str(e)[:200]}', flush=True)
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            df.to_csv(path, index=False)
    print(f'done {dataset} / {cls}', flush=True)
    return dataset, cls, []


def main(args):
    # prepare the posteriors sequentially (downloads, cache), then run setups in parallel, heaviest first
    n_classes = {}
    for d, c in setups():
        if (args.datasets is None or d in args.datasets) and (args.classifiers is None or c in args.classifiers):
            n_classes[(d, c)] = load_setup(d, c, repeats=args.repeats, samples_per_class=args.samples_per_class).n_classes
    jobs = sorted(n_classes, key=lambda dc: -n_classes[dc])
    results = Parallel(n_jobs=args.n_jobs)(delayed(run_setup)(d, c, args) for d, c in jobs)
    for dataset, cls, problems in results:
        if problems:
            print(f'skipped {dataset} / {cls}: {"; ".join(problems)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=None)
    parser.add_argument('--classifiers', nargs='+', default=None)
    parser.add_argument('--tasks', nargs='+', default=list(TASKS))
    parser.add_argument('--methods', nargs='+', default=None)
    parser.add_argument('--repeats', type=int, default=REPEATS)
    parser.add_argument('--n_jobs', type=int, default=1)
    parser.add_argument('--samples_per_class', type=int, default=SAMPLES_PER_CLASS, help='sample size n = this * K')
    warnings.filterwarnings('ignore', category=UserWarning)
    main(parser.parse_args())
