"""
Error as a function of the sample size (multiclass label shift; logistic regression on the UCI datasets only).

    python run_label_shift.py --classifiers lr --samples_per_class 5   # idem 10, 25, 50, 200 (100 = main runs)
    python plot_generation_scripts/gen_err_by_samplesize_mc.py

For each method and sample size n = s*K, the mean error per dataset is aggregated across datasets by the geometric
mean (as in gen_err_by_shift_mc.py). Also prints, per task and sample size, the median error ratio of each method
against the strongest native (the native with the best mean rank at that sample size).
"""
import os
import sys
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_label_shift import results_dir
from tables_label_shift import ERROR, method_groups, strongest, display_name
from gen_err_by_shift_mc import SHOW, TITLE

SIZES = [5, 10, 25, 50, 100, 200]


def load_sizes(task, repeats=100):
    dfs = []
    for s in SIZES:
        files = glob(os.path.join(results_dir(repeats, s), task, '*__lr.csv'))
        if files:
            d = pd.concat([pd.read_csv(f, usecols=['method', 'dataset', 'id', ERROR[task]]) for f in files])
            dfs.append(d.assign(s=s))
    df = pd.concat(dfs, ignore_index=True)
    # keep the (dataset, size) pairs where all methods are present
    methods = [m for _, ms in method_groups(task) for m in ms]
    df = df[df.method.isin(methods)]
    n = df.groupby(['s', 'dataset']).method.nunique()
    keep = n[n == df.method.nunique()].index
    return df.set_index(['s', 'dataset']).loc[keep].reset_index()


def main(out='figures/err_by_samplesize_mc.pdf'):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, task in zip(axes, SHOW):
        df = load_sizes(task)
        groups = method_groups(task)
        natives = groups[0][1] + groups[1][1]
        M = df.groupby(['s', 'dataset', 'method'])[ERROR[task]].mean().unstack()
        G = np.exp(np.log(np.maximum(M, 1e-6)).groupby(level='s').mean())
        for m in SHOW[task]:
            ax.plot(G.index, G[m], marker='o', lw=2, ls='-' if m in natives else '--', label=display_name(m).replace('>', r'$\to$'))
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(SIZES)
        ax.set_xticklabels([f'{s}K' for s in SIZES])
        ax.set_xlabel('sample size $n$', fontsize=10)
        ax.set_title(TITLE[task], fontsize=11)
        ax.tick_params(which='both', labelsize=8)
        ax.grid(True, which='both', axis='y', ls='--', lw=0.5, alpha=0.7)
        ax.legend(fontsize=7, loc='lower left')
        # ratio to the strongest native per size
        print(f'\n{task}: datasets per size', df.groupby('s').dataset.nunique().to_dict())
        rows = {}
        for s, Ms in M.groupby(level='s'):
            top = strongest(Ms, groups[1][1])
            rows[s] = pd.concat([Ms.div(Ms[top], axis=0).median().round(2).astype(object), pd.Series({'strongest': top})])
        print(pd.DataFrame(rows).to_string())
    axes[0].set_ylabel('error', fontsize=10)
    plt.tight_layout()
    plt.savefig(out, bbox_inches='tight')
    print(f'saved {out}')


if __name__ == '__main__':
    main()
