"""
Error by shift magnitude (multiclass label-shift experiments).

    python plot_generation_scripts/gen_err_by_shift_mc.py

Within each (dataset, classifier) setup the test samples are split into quintiles of the shift (mean absolute
difference between the sample prevalence and the training prevalence); for each method, the mean error in each
quintile is computed per setup and then aggregated across setups by the geometric mean, so that every setup weighs
the same in every point and the scale of the error (which varies a lot across datasets) does not dominate. Binning on
the raw shift instead would mix different datasets in each bin (the shift range shrinks with the number of classes).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tables_label_shift import load, ERROR, REPEATS, display_name

N_Q = 5
# natives: baseline, common methods, strongest; adapted: the 2 best by u in the main table from each of the other two
# tasks
SHOW = {
    'calibration': ['Uncal', 'TS', 'LasCal', 'LS-Bin', 'KDEy>Cal(KDE)', 'RLLS>Cal(KDE)', 'O-LEAP>Cal(KDE)', 'DoC>Cal(KDE)'],
    'quantification': ['CC', 'ACC', 'EMQ', 'KDEy', 'LS-Bin>Quant', 'Uncal>Quant', 'O-LEAP>Quant', 'DoC>Quant'],
    'cap': ['Naive', 'ATC', 'DoC', 'Q-COTT', 'O-LEAP', 'LS-Bin>CAP', 'TS>CAP', 'KDEy>CAP', 'RLLS>CAP'],
}
TITLE = {'calibration': 'Calibration (class-wise ECE)', 'quantification': 'Quantification (AE)', 'cap': 'CAP (AE)'}


def curves(task, repeats=REPEATS):
    df, methods, groups = load(task, repeats)
    natives = set(groups[0][1] + groups[1][1])
    df = df[df.method.isin(SHOW[task])].copy()
    # quintile of the shift within each setup (shift is a property of the sample, identical across methods)
    q = df.groupby(['dataset', 'classifier'])['shift'].transform(
        lambda s: np.minimum((s.rank(method='first') - 1) * N_Q // len(s), N_Q - 1))
    df['q'] = q.astype(int)
    m = df.groupby(['method', 'q', 'dataset', 'classifier'])[ERROR[task]].mean()
    g = np.exp(np.log(np.maximum(m, 1e-6)).groupby(level=[0, 1]).mean()).unstack()  # (method, quintile)
    return g.loc[SHOW[task]], natives


def main(out='figures/err_by_shift_mc.pdf'):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, task in zip(axes, SHOW):
        g, natives = curves(task)
        for i, (m, row) in enumerate(g.iterrows()):
            ax.plot(np.arange(1, N_Q + 1), row.values, marker='o', lw=2,
                    ls='-' if m in natives else '--', label=display_name(m).replace('>', r'$\to$'))
        ax.set_yscale('log')
        ax.set_xticks(np.arange(1, N_Q + 1))
        ax.set_xlabel('shift quintile', fontsize=10)
        ax.set_title(TITLE[task], fontsize=11)
        ax.tick_params(which='both', labelsize=8)
        ax.grid(True, which='both', axis='y', ls='--', lw=0.5, alpha=0.7)
        ax.legend(fontsize=7, loc='upper left')
    axes[0].set_ylabel('error', fontsize=10)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, bbox_inches='tight')
    print(f'saved {out}')


if __name__ == '__main__':
    main()
