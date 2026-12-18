"""
Transfer of quality across tasks, as scatter plots (one panel per reduction family).

    python plot_generation_scripts/gen_transfer_plots_mc.py

Each point is a (setup, source method): x = error of the source method in its own task, y = error of the adapted
method in the target task. Both are log errors centred within the setup (minus the mean over the source methods of
that setup), so that the differences in difficulty across datasets, which would correlate source and target errors
for free, are removed; what remains is what the within-setup Spearman correlation of the transfer table measures.
Each panel reports the median within-setup rho (as in the table), the Pearson correlation of the centred values,
and the least-squares slope (log-log: the fraction of a ratio of source errors that carries over to the adapted
methods). Ticks are shown as ratios to the typical (geometric mean) error of the source methods in the setup.
"""
import os
import sys
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_label_shift import RESULTS_DIR
from tables_label_shift import ERROR, REPEATS, load, transfer, transfer_families, display_name

TASK_NAME = {'calibration': 'calibration', 'quantification': 'quantification', 'cap': 'CAP'}
ERR_NAME = {'ece_cw': 'class-wise ECE', 'ece_top': 'top-label ECE', 'ae': 'AE'}


def ratio_ticks(ax, lim):
    """the axes are centred log errors; ticks are shown as ratios to the typical error of the setup (x1/2, x1, x2, ...)"""
    ks = [k for k in range(-6, 7) if abs(k * np.log(2)) <= lim]
    labels = [r'$\times 1$' if k == 0 else (rf'$\times {2 ** k}$' if k > 0 else rf'$\times 1/{2 ** -k}$') for k in ks]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([k * np.log(2) for k in ks])
        axis.set_ticklabels(labels)


def centred(M):
    L = np.log(np.maximum(M, 1e-8))
    return L.sub(L.mean(axis=1), axis=0)


def main(out='figures/transfer_mc.pdf'):
    data = {task: load(task, REPEATS) for task in ERROR}
    data['cap_region'] = pd.concat([pd.read_csv(f) for f in glob(os.path.join(RESULTS_DIR, f'r{REPEATS}', 'cap_region', '*.csv'))],
                                   ignore_index=True)
    table = transfer(data).set_index('family')
    fams = transfer_families()
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 12))
    for ax, (name, src_task, src_err, sources, pattern, tgt_task) in zip(axes.flat, fams):
        sdf = data['cap_region'] if src_task == 'cap' else data[src_task][0]
        tdf = data[tgt_task][0]
        setups = tdf.groupby(['dataset', 'classifier']).size().index
        S = sdf[sdf.method.isin(sources)].groupby(['dataset', 'classifier', 'method'])[src_err].mean().unstack()
        adapted = {pattern.format(s): s for s in sources}
        T = tdf[tdf.method.isin(adapted)].groupby(['dataset', 'classifier', 'method'])[ERROR[tgt_task]].mean()
        T = T.unstack().rename(columns=adapted)
        idx = S.index.intersection(T.index).intersection(setups)
        X, Y = centred(S.loc[idx, sources]), centred(T.loc[idx, sources])
        for s in sources:
            ax.scatter(X[s], Y[s], s=14, alpha=0.6, label=display_name(s))
        lim = np.nanmax(np.abs(np.r_[X.values.ravel(), Y.values.ravel()])) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color='grey', lw=0.8, ls=':')
        ax.axhline(0, color='grey', lw=0.5)
        ax.axvline(0, color='grey', lw=0.5)
        x, y = X.values.ravel(), Y.values.ravel()
        r = np.corrcoef(x, y)[0, 1]
        slope = (x @ y) / (x @ x)  # least squares through the origin (centred data)
        ax.plot([-lim, lim], [-slope * lim, slope * lim], color='black', lw=1.2)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ratio_ticks(ax, lim)
        ax.set_title(name.replace('$\\to$', r'$\to$'), fontsize=11)
        ax.text(0.03, 0.97, f'median within-setup $\\rho$ = {table.loc[name, "median rho"]:.2f}\n'
                            f'Pearson (centred) = {r:.2f}\nslope = {slope:.2f}', transform=ax.transAxes, va='top', fontsize=9)
        src_lab = f'{TASK_NAME[src_task]} {ERR_NAME[src_err]}' + (' (per region)' if src_task == 'cap' else '')
        ax.set_xlabel(f'source: {src_lab}, relative to the setup', fontsize=8)
        ax.set_ylabel(f'adapted: {TASK_NAME[tgt_task]} {ERR_NAME[ERROR[tgt_task]]}, relative to the setup', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, loc='lower right', markerscale=1.2)
    plt.tight_layout()
    plt.savefig(out, bbox_inches='tight')
    print(f'saved {out}')


if __name__ == '__main__':
    main()
