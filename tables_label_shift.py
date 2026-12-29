"""
Tables for the multiclass label-shift experiments (results of run_label_shift.py).

    python tables_label_shift.py [--repeats 100]

How methods are compared. The claim of the paper is not that adapted methods (obtained via reductions) beat the
native ones, but that they behave like members of the native family. Hence, for each method M and each sample, the
position of M among the native methods N_1..N_n is

    u = (#natives with larger error + 0.5 #natives with equal error) / n   in [0, 1],

whose expected value is 1/2 if M were exchangeable with the natives ("just another native method"). u is
averaged within each (dataset, classifier) setup, and a two-sided Wilcoxon signed-rank test of the setup means
against 1/2 (Holm-corrected across the methods of a task) labels M as better (+), indistinguishable (=), or worse
(-) than a typical native method. Setups, not samples, are the unit of the test since the samples of a setup share
the validation set and the fitted method. As the win rates ignore magnitudes, they are complemented with the error
ratio: the median across setups of err(M) / median_i err(N_i). Methods identical to a native one (e.g., Uncal>CAP
is AC) are detected and reported as such, and are not tested.

Outputs:
  - fulltables_mc/{task}.pdf: full tables in the format of the previous version of the paper (methods in columns
    grouped as Baseline | Native | From <task> | From <task>; (classifier, dataset) in rows) with the new bottom rows;
  - tables/{task}_summary.tex: compact summary, with the position u by classifier-strength tier
    (validation-accuracy terciles across setups);
  - tables/transfer.tex: does the quality of a method in the source task transfer to the target task?
"""
import argparse
import os
import sys
from glob import glob
from os.path import join

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon, spearmanr, binomtest

from interconnections.data import DATASETS, NEURAL, load_setup
from interconnections.methods import calibrators, quantifiers, caps, quantifier_based_caps
from run_label_shift import RESULTS_DIR

REPEATS = 100
CLASSIFIERS = ['lr', 'nb', 'knn', 'roberta', 'cnn']  # MLP dropped (subsumed by the neural setups)
CLS_NAME = {'lr': 'LR', 'nb': 'NB', 'knn': '$k$NN', 'mlp': 'MLP', 'roberta': 'RoBERTa', 'cnn': 'CNN'}
ALL_DATASETS = DATASETS + [d for ds in NEURAL.values() for d in ds]
ERROR = {'calibration': 'ece_cw', 'quantification': 'ae', 'cap': 'ae'}
TIERS = ['weak', 'medium', 'strong']
TITLE = {'calibration': 'Calibration', 'quantification': 'Quantification', 'cap': 'CAP'}
ALPHA = 0.05
CELL_COLOUR, MAX_INTENSITY = 'olive', 40  # full tables: single pastel hue (xcolor name), max intensity (%)
WIN_COLOUR = 'gray!20'  # Wins rows: win rate above the chance level
VERDICT_TEX = {'+': r'$\blacktriangle$', '=': r'$\approx$', '-': r'$\triangledown$'}


def method_groups(task, quant2cal_variants=False):
    """
    ordered column groups: (group title, [methods]); the first group is the baseline, the second the natives.
    Calibration: the density form of Quant->Cal (internal name X>Cal(KDE)) is the default and is shown as X->Cal;
    with quant2cal_variants (appendix), the quantifier-based calibrators are shown in both forms, side by side
    (X->Cal(PrRa): prior ratio with BCTS, internal name X>Cal; X->Cal(Dens): density form), without the CAP group.
    The prior ratio on the raw posteriors (X>Cal(raw)) is on disk but no longer reported
    """
    cal, quant, cap = list(calibrators()), list(quantifiers(1)), list(caps(1))
    cap_src = cap + list(quantifier_based_caps(1))  # CAP sources: all the CAP natives (Q-COTT, O-LEAP via the global model)
    if task == 'calibration' and quant2cal_variants:
        return [('Baseline', ['Uncal']), ('Native', cal[1:]),
                ('From quantification', [m for q in quant for m in (f'{q}>Cal', f'{q}>Cal(KDE)')])]
    if task == 'calibration':
        return [('Baseline', ['Uncal']), ('Native', cal[1:]),
                # MLPE->Cal: the shift-unaware Nadaraya-Watson map (ablation: map vs prior estimate)
                ('From quantification', ['MLPE>Cal(KDE)'] + [f'{q}>Cal(KDE)' for q in quant]),
                ('From CAP', [f'{c}>Cal(KDE)' for c in cap_src])]  # prior-ratio forms: appendix (quantifiers only)
    if task == 'quantification':
        # MLPE: trivial baseline (not a source of Quant->X; MLPE->CAP = Naive and MLPE->Cal(PrRa) = BCTS)
        return [('Baseline', ['MLPE'] + quant[:1]), ('Native', quant[1:]),
                ('From calibration', [f'{c}>Quant' for c in cal]),
                ('From CAP', [f'{c}>Quant' for c in cap_src])]
    if task == 'cap':
        return [('Baseline', ['Naive']), ('Native', cap[1:] + list(quantifier_based_caps(1))),
                ('From calibration', [f'{c}>CAP' for c in cal]),
                ('From quantification', [f'{q}>CAP' for q in quant])]


def load(task, repeats, quant2cal_variants=False):
    files = glob(join(RESULTS_DIR, f'r{repeats}', task, '*.csv'))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    groups = method_groups(task, quant2cal_variants)
    methods = [m for _, ms in groups for m in ms]
    df = df[df.method.isin(methods) & df.dataset.isin(ALL_DATASETS) & df.classifier.isin(CLASSIFIERS)]
    # keep only complete (dataset, classifier) setups, so that all methods are compared on the same samples
    present = [m for m in methods if m in set(df.method)]
    counts = df.groupby(['dataset', 'classifier']).size()
    complete = counts[counts == len(present) * repeats].index
    df = df.set_index(['dataset', 'classifier']).loc[complete].reset_index()
    groups = [(g, [m for m in ms if m in present]) for g, ms in groups]
    return df, present, groups


def wide(df, value):
    return df.pivot_table(index=['dataset', 'classifier', 'id'], columns='method', values=value)


def classifier_strength(repeats):
    """validation accuracy of each (dataset, classifier) (= the prediction of the Naive CAP method), and its tier"""
    df, _, _ = load('cap', repeats)
    acc = df[df.method == 'Naive'].groupby(['dataset', 'classifier']).estim_acc.first()
    return acc, pd.qcut(acc, 3, labels=TIERS)


# ---------------------------------------------------------------------------------------------------------------
# comparison against the native methods
# ---------------------------------------------------------------------------------------------------------------

def identical_to(W, methods, references):
    """maps each adapted method whose errors coincide with those of a native (or baseline) method to that method"""
    return {m: n for m in methods if m not in references for n in references if np.allclose(W[m], W[n], atol=1e-10)}


UNTESTED = set()  # MLPE and MLPE>Cal(KDE) are now tested like the other baselines


def compare_to_natives(df, error, methods, natives, tier, baselines=()):
    """
    for each method: win rates Pr(M >= j natives), position u (overall and by tier), error ratio, and the verdict of
    the two-sided test; natives are compared against the remaining natives; the UNTESTED methods get no verdict
    """
    W = wide(df, error)
    setups = W.index.droplevel('id')
    means = W.groupby(level=[0, 1]).mean()
    same = identical_to(W, methods, list(baselines) + list(natives))
    rows, pvals, pvals_top = {}, {}, {}
    for m in methods:
        ref = [n for n in natives if n != m]
        E, e = W[ref].values, W[[m]].values
        u = ((E > e).sum(axis=1) + 0.5 * (E == e).sum(axis=1)) / len(ref)
        beaten = (e <= E).sum(axis=1)
        u_setup = pd.Series(u, index=setups).groupby(level=[0, 1]).mean()
        row = {f'win{j}': (beaten >= j).mean() for j in range(1, len(natives) + 1)}
        row.update(u=u.mean(), ratio=(means[m] / means[ref].median(axis=1)).median(), same=same.get(m, ''))
        u_tier = tier.reindex(u_setup.index).values
        for t in TIERS:
            row[f'u_{t}'] = u_setup[u_tier == t].mean()
        # pairwise against the strongest native overall (best mean rank among the natives across setups); a native is
        # compared with the strongest of the other natives
        top = strongest(means, [n for n in natives if n != m])
        diff = (means[m] - means[top]).values
        row.update(top=top, ratio_top=(means[m] / means[top]).median(), win_top=(diff < 0).mean() + 0.5 * (diff == 0).mean())
        rows[m] = row
        if m not in natives and m not in same and m not in UNTESTED:
            pvals[m] = wilcoxon(u_setup.values - 0.5).pvalue
            pvals_top[m] = (wilcoxon(diff).pvalue, np.median(diff))
    reject = holm(pvals)
    reject_top = holm({m: p for m, (p, _) in pvals_top.items()})
    for m, row in rows.items():
        if m in pvals:
            row['verdict'] = ('+' if row['u'] > 0.5 else '-') if reject[m] else '='
            row['verdict_top'] = ('+' if pvals_top[m][1] < 0 else '-') if reject_top[m] else '='
        else:
            row['verdict'] = row['verdict_top'] = ''
    return pd.DataFrame(rows).T


def strongest(means, natives):
    """the native with the best mean rank (lowest error = rank 1) across setups"""
    return means[natives].rank(axis=1).mean().idxmin()


def holm(pvals):
    """Holm step-down correction: method -> whether H0 is rejected"""
    order = sorted(pvals, key=pvals.get)
    reject, still = {}, True
    for i, m in enumerate(order):
        still = still and pvals[m] * (len(order) - i) < ALPHA
        reject[m] = still
    return reject


# ---------------------------------------------------------------------------------------------------------------
# full tables (previous format, new bottom rows)
# ---------------------------------------------------------------------------------------------------------------

def display_name(m, quant2cal_variants=False):
    """paper names: X>Cal(KDE) -> X>Cal (density form, the default); with quant2cal_variants, X>Cal(Dens) and
    X>Cal(PrRa) (prior-ratio form, internal name X>Cal); LasCal (internal) -> LaSCal (the authors' spelling)"""
    m = m.replace('LasCal', 'LaSCal')
    if m.endswith('>Cal(KDE)'):
        return m.replace('>Cal(KDE)', '>Cal(Dens)' if quant2cal_variants else '>Cal')
    if m.endswith('>Cal') and quant2cal_variants:
        return m + '(PrRa)'
    return m


def tex_name(m, quant2cal_variants=False):
    m = display_name(m, quant2cal_variants)
    return r'\texttt{' + m.replace('>', r'$\rightarrow$').replace('_', r'\_') + '}'


def fmt_err(v):
    return f'{v:.3f}'.lstrip('0') if v < 1 else f'{v:.2f}'


def full_table(task, df, methods, groups, cmp, out_dir, error=None, name=None, quant2cal_variants=False):
    error = error or ERROR[task]
    name = name or task
    natives = groups[1][1]
    W = wide(df, error)
    rk = pd.Series(rankdata(np.round(W[methods].values, 8), axis=1).mean(axis=0), index=methods)
    means = df.groupby(['classifier', 'dataset', 'method'])[error].mean()
    datasets = [d for d in ALL_DATASETS if d in set(df.dataset)]
    classifiers = [c for c in CLASSIFIERS if c in set(df.classifier)]

    def cells(values):
        # single hue: intensity grows with quality (worst = no colour, best = most intense), on the log of the error
        # (errors in a row can span an order of magnitude; a linear scale would let one outlier flatten the rest);
        # bold for the best
        lv = np.log(np.maximum(values, 1e-12))
        lo, hi = lv.min(), lv.max()
        out = []
        for v, l in zip(values, lv):
            t = 0 if hi == lo else (hi - l) / (hi - lo)  # 1 = best, 0 = worst
            s = r'\textbf{' + fmt_err(v) + '}' if l == lo else fmt_err(v)
            out.append((r'\cellcolor{' + CELL_COLOUR + f'!{int(round(MAX_INTENSITY * t))}' + '}' if t > 0 else '') + s)
        return out

    def bottom_row(label, fn, first='', natives_too=False):
        # the native methods are the reference, not compared with one another (blank cells)
        return first + ' & ' + label + ' & ' + ' & '.join(
            fn(m, cmp.loc[m]) if natives_too or m not in natives else '--' for m in methods) + r'\\'

    lines = [r'\begin{tabular}{cl|' + '|'.join('c' * len(ms) for _, ms in groups) + r'}\toprule',
             r'\multicolumn{2}{c}{} & ' + ' & '.join(
                 r'\multicolumn{' + str(len(ms)) + '}{c' + ('|' if i < len(groups) - 1 else '') + '}{' + g + '}'
                 for i, (g, ms) in enumerate(groups)) + r'\\',
             r'\multicolumn{2}{c}{} & ' + ' & '.join(
                 r'\begin{sideways}' + tex_name(m, quant2cal_variants) + r'\;\end{sideways}' for m in methods) + r'\\\midrule']
    for cls in classifiers:
        dsets = [d for d in datasets if (cls, d, methods[0]) in means.index]
        for j, d in enumerate(dsets):
            first = (r'\multirow{' + str(len(dsets)) + r'}{*}{\begin{sideways}' + CLS_NAME[cls] +
                     r'\;\end{sideways}}' if j == 0 else '')
            vals = [means[(cls, d, m)] for m in methods]
            lines.append(first + r' & \texttt{' + d.replace('_', r'\_') + '} & ' + ' & '.join(cells(vals)) + r'\\')
        lines.append(r'\midrule')
    n = len(natives)
    for j in range(1, n + 1):
        first = r'\multirow{' + str(n) + r'}{*}{\begin{sideways}Wins\;\end{sideways}}' if j == 1 else ''
        chance = 1 - j / (n + 1)  # expected if M were exchangeable with the natives
        lines.append(bottom_row(r'$\Pr(M\succeq ' + str(j) + r'N)$ {\tiny(' + f'{100 * chance:.0f}' + r'\%)}',
                                lambda m, r: (r'\cellcolor{' + WIN_COLOUR + '}' if r[f'win{j}'] > chance else '') +
                                f'{100 * r[f"win{j}"]:.1f}\\%', first))
    lines.append(r'\midrule')
    lines.append(bottom_row('Position $u$ {\\tiny(.50)}', lambda m, r: (
        r'$\equiv$\,' + tex_name(r['same']) if r['same'] else
        f'{r["u"]:.2f}' + (VERDICT_TEX[r['verdict']] if r['verdict'] else ''))))
    lines.append(bottom_row('Error ratio', lambda m, r: f'{r["ratio"]:.2f}'))
    top_name = cmp.loc[[m for _, ms in groups[2:] for m in ms], 'top'].mode()[0]
    lines.append(bottom_row(r'vs.\ ' + tex_name(top_name), lambda m, r: (
        '--' if r['same'] else f'{r["ratio_top"]:.2f}' + ('' if r['top'] == top_name else r'$^\dagger$') +
        (VERDICT_TEX[r['verdict_top']] if r['verdict_top'] else ''))))
    best = set(rk.sort_values().index[:3])
    lines.append(bottom_row('Ave Rank', lambda m, r: (r'\textbf{%.2f}' if m in best else '%.2f') % rk[m], natives_too=True))
    lines.append(r'\bottomrule\end{tabular}')

    tabular = join(out_dir, 'tabular', f'{name}.tex')
    os.makedirs(os.path.dirname(tabular), exist_ok=True)
    with open(tabular, 'wt') as f:
        f.write('\n'.join(lines))
    try:
        from pytables.tools import tabular2pdf
        tabular2pdf(tabular, join(out_dir, f'{name}.pdf'), landscape=False, resizebox=True)
    except Exception as e:
        print(f'could not compile the pdf for {name}: {e}')


# ---------------------------------------------------------------------------------------------------------------
# compact summary
# ---------------------------------------------------------------------------------------------------------------

def _extra_cells(r, top_name):
    dagger = '' if r['top'] == top_name else r'$^\dagger$'
    test = (r'$\equiv$\,' + tex_name(r['same'])) if r['same'] else (VERDICT_TEX[r['verdict_top']] if r['verdict_top'] else '')
    return f' & {r["ratio_top"]:.2f}{dagger} & {test}'


def summary_latex(task, df, groups, cmp, tier_ranges, cmp_extra=None, extra_name=''):
    """cmp_extra (optional): the comparison under a second error measure, of which the pairwise verdict against its
    strongest native is appended as two extra columns (used for the Brier robustness check in calibration)"""
    error = ERROR[task]
    mean = df.groupby('method')[error].mean()
    strongest_name = cmp.loc[[m for m in groups[2][1] + groups[3][1]], 'top'].mode()[0]
    extra = cmp_extra is not None
    if extra:
        extra_top = cmp_extra.loc[[m for m in groups[2][1] + groups[3][1]], 'top'].mode()[0]
    ncols = 8 + len(TIERS) + (2 if extra else 0)
    lines = [r'\begin{tabular}{lrr|rc|rrc|' + 'r' * len(TIERS) + ('|rc' if extra else '') + r'}\toprule',
             r' & & & \multicolumn{2}{c|}{position $u$} & \multicolumn{3}{c|}{vs.\ strongest native (' + tex_name(strongest_name) + r')} & \multicolumn{' +
             str(len(TIERS)) + (r'}{c|}' if extra else r'}{c}') + r'{$u$ by classifier strength}' +
             (r' & \multicolumn{2}{c}{' + extra_name + r' vs.\ ' + tex_name(extra_top) + '}' if extra else '') + r'\\',
             r'Method & mean ' + error.replace('_', r'\_') + r' & ratio & $u$ & test & ratio & wins & test & ' +
             ' & '.join(f'{t} ({tier_ranges[t]})' for t in TIERS) + (r' & ratio & test' if extra else '') + r'\\\midrule']
    for g, ms in groups:
        lines.append(r'\multicolumn{' + str(ncols) + r'}{l}{\textit{' + g + r'}}\\')
        for m in ms:
            r = cmp.loc[m]
            test = (r'$\equiv$\,' + tex_name(r['same'])) if r['same'] else (VERDICT_TEX[r['verdict']] if r['verdict'] else '')
            test_top = VERDICT_TEX[r['verdict_top']] if r['verdict_top'] else ''
            top = '' if r['top'] == strongest_name else r'$^\dagger$'
            lines.append(r'\quad ' + tex_name(m) + f' & {fmt_err(mean[m])} & {r["ratio"]:.2f} & {r["u"]:.2f} & {test} & ' +
                         f'{r["ratio_top"]:.2f}{top} & {100 * r["win_top"]:.0f}\\% & {test_top} & ' +
                         ' & '.join(f'{r[f"u_{t}"]:.2f}' for t in TIERS) + (_extra_cells(cmp_extra.loc[m], extra_top) if extra else '') + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------------------------------------------
# robustness of the tests: datasets as blocks, and bootstrap CIs of the ratio to the strongest native
# ---------------------------------------------------------------------------------------------------------------

def by_dataset(df):
    """merges the classifiers of each dataset into one block (they share the split): 'classifier' becomes constant"""
    d = df.copy()
    d['id'] = d['id'].astype(str) + '_' + d['classifier']
    d['classifier'] = 'all'
    return d


def bootstrap_ci(x, n=2000, seed=0):
    """95% percentile cluster-bootstrap CI of the median of the setup-level series x (indexed by dataset first):
    datasets are resampled with replacement, each carrying all its setups (classifiers sharing the split)"""
    rng = np.random.default_rng(seed)
    clusters = [g.values for _, g in x.groupby(level=0)]
    meds = [np.median(np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]))
            for _ in range(n)]
    return np.percentile(meds, 2.5), np.percentile(meds, 97.5)


def ci_latex(data, tier):
    """appendix: per task and tested method, the two effect sizes of the main tables (error ratio w.r.t. the median
    native, ratio w.r.t. the strongest native) with their 95% cluster-bootstrap CIs (datasets resampled)"""
    lines = [r'\begin{tabular}{lcc}\toprule',
             r'Method & error ratio [95\% CI] & vs.\ strongest native [95\% CI]\\\midrule']
    for task in ERROR:
        df, methods, groups = data[task]
        natives, base = groups[1][1], groups[0][1]
        a = compare_to_natives(df, ERROR[task], methods, natives, tier, baselines=base)
        means = wide(df, ERROR[task]).groupby(level=[0, 1]).mean()
        top = a.loc[[m for m in methods if a.loc[m, 'verdict']], 'top'].mode()[0]
        lines.append(r'\multicolumn{3}{l}{\textit{' + TITLE[task] + r'} (strongest native: ' + tex_name(top) + r')}\\')
        for m in methods:
            r = a.loc[m]
            if not r['verdict']:
                continue
            lo, hi = bootstrap_ci(means[m] / means[[n for n in natives if n != m]].median(axis=1))
            lo_t, hi_t = bootstrap_ci(means[m] / means[r['top']])
            dagger = '' if r['top'] == top else r'$^\dagger$'
            lines.append(r'\quad ' + tex_name(m) + f' & {r["ratio"]:.2f} [{lo:.2f}, {hi:.2f}] & '
                         f'{r["ratio_top"]:.2f}{dagger} [{lo_t:.2f}, {hi_t:.2f}]' + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    return '\n'.join(lines)


def blocks_latex(data, tier):
    """per task and tested method: verdicts with setups as units vs. datasets as blocks (family-level position u and
    pairwise against the strongest native), and the median ratio to the strongest native with its bootstrap CI"""
    lines = [r'\begin{tabular}{lrcc|rcc}\toprule',
             r' & \multicolumn{3}{c|}{position $u$} & \multicolumn{3}{c}{vs.\ strongest native}\\',
             r'Method & $u$ & setups & datasets & ratio [95\% CI] & setups & datasets\\\midrule']
    for task in ERROR:
        df, methods, groups = data[task]
        natives, base = groups[1][1], groups[0][1]
        a = compare_to_natives(df, ERROR[task], methods, natives, tier, baselines=base)
        b = compare_to_natives(by_dataset(df), ERROR[task], methods, natives, tier, baselines=base)
        means = wide(df, ERROR[task]).groupby(level=[0, 1]).mean()
        top = a.loc[[m for m in methods if a.loc[m, 'verdict']], 'top'].mode()[0]
        lines.append(r'\multicolumn{7}{l}{\textit{' + TITLE[task] + r'} (strongest native: ' + tex_name(top) + r')}\\')
        for m in methods:
            r = a.loc[m]
            if not r['verdict']:
                continue
            lo, hi = bootstrap_ci(means[m] / means[r['top']])
            dagger = '' if r['top'] == top else r'$^\dagger$'
            lines.append(r'\quad ' + tex_name(m) + f' & {r["u"]:.2f} & {VERDICT_TEX[r["verdict"]]} & '
                         f'{VERDICT_TEX[b.loc[m, "verdict"]]} & {r["ratio_top"]:.2f}{dagger} [{lo:.2f}, {hi:.2f}] & '
                         f'{VERDICT_TEX[r["verdict_top"]]} & {VERDICT_TEX[b.loc[m, "verdict_top"]]}' + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------------------------------------------
# calibration: split of the Brier gain, and robustness to the number of ECE bins
# ---------------------------------------------------------------------------------------------------------------

def brier_split_latex(df, groups, tier):
    """
    where does the Brier gain over Uncal come from? Per method (medians across setups of the setup means): change of
    accuracy, fraction of instances whose argmax is changed, and the Brier gain (in % of the Brier of Uncal) due to
    those instances and to the rest. Last columns: the pairwise comparison against the strongest native when only the
    gain on the unchanged instances is credited, i.e., under brier_same = brier(Uncal) - gain_same (same accounting for
    every method, natives included)
    """
    df = df.assign(brier_same=df.brier + df.gain_chg)
    methods = [m for _, ms in groups for m in ms]
    cmp = compare_to_natives(df, 'brier_same', methods, groups[1][1], tier, baselines=groups[0][1])
    S = df.groupby(['dataset', 'classifier', 'method'])[['acc', 'frac_chg', 'gain_chg', 'gain_same', 'brier']].mean()
    base = S.xs('Uncal', level='method')
    top_name = cmp.loc[[m for m in groups[2][1] + groups[3][1]], 'top'].mode()[0]
    lines = [r'\begin{tabular}{l|rr|rrr|rc}\toprule',
             r' & & & \multicolumn{3}{c|}{Brier gain over Uncal (\%)} & \multicolumn{2}{c}{unchanged only vs.\ ' +
             tex_name(top_name) + r'}\\',
             r'Method & $\Delta$acc (pp) & changed & total & changed & unchanged & ratio & test\\\midrule']
    for g, ms in groups:
        if g == 'Baseline':
            continue
        lines.append(r'\multicolumn{8}{l}{\textit{' + g + r'}}\\')
        for m in ms:
            M = S.xs(m, level='method').loc[base.index]
            dacc = 100 * (M.acc - base.acc).median()
            chg = 100 * M.frac_chg.median()
            gc, gs = 100 * (M.gain_chg / base.brier).median(), 100 * (M.gain_same / base.brier).median()
            gt = 100 * ((M.gain_chg + M.gain_same) / base.brier).median()
            lines.append(r'\quad ' + tex_name(m) + f' & {dacc:+.1f} & {chg:.1f}\\% & {gt:.1f} & {gc:.1f} & {gs:.1f}' +
                         _extra_cells(cmp.loc[m], top_name) + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    return '\n'.join(lines), cmp


METRIC_TEX = {'ece_cw': r'ECE$_\text{cw}$', 'ece_top': r'ECE$_\text{top}$', 'brier': 'Brier'}


def metrics_latex(df, groups, tier, metrics=('ece_cw', 'ece_top', 'brier')):
    """per metric: mean across samples, and the pairwise comparison (ratio, test) against the strongest native under
    that metric (natives: mean only, since they are the reference of the test)"""
    methods = [m for _, ms in groups for m in ms]
    adapted = groups[2][1] + groups[3][1]
    cmps = {e: compare_to_natives(df, e, methods, groups[1][1], tier, baselines=groups[0][1]) for e in metrics}
    tops = {e: c.loc[adapted, 'top'].mode()[0] for e, c in cmps.items()}
    means = {e: df.groupby('method')[e].mean() for e in metrics}
    lines = [r'\begin{tabular}{l|' + '|'.join('rrc' for _ in metrics) + r'}\toprule',
             ' & ' + ' & '.join(r'\multicolumn{3}{c' + ('|' if i < len(metrics) - 1 else '') + '}{' + METRIC_TEX[e] +
                                r' (vs.\ ' + tex_name(tops[e]) + ')}' for i, e in enumerate(metrics)) + r'\\',
             'Method & ' + ' & '.join('mean & ratio & test' for _ in metrics) + r'\\\midrule']
    natives = set(groups[1][1])
    tested = [m for m in methods if m not in natives]
    bold = lambda s, best: r'\textbf{' + s + '}' if best else s
    # best per column, compared on the displayed (rounded) values so that ties are all bold
    best_mean = {e: min(fmt_err(means[e][m]) for m in methods) for e in metrics}
    best_ratio = {e: min(round(cmps[e].loc[m, 'ratio_top'], 2) for m in tested) for e in metrics}

    def cells(m, e):
        mean = fmt_err(means[e][m])
        out = ' & ' + bold(mean, mean == best_mean[e])
        if m in natives:  # natives are the reference, not part of the test: mean only (no ratio, no dagger)
            return out + ' & & '
        r = cmps[e].loc[m]
        test = (r'$\equiv$\,' + tex_name(r['same'])) if r['same'] else (VERDICT_TEX[r['verdict_top']] if r['verdict_top'] else '')
        return out + f' & {bold(f"{r.ratio_top:.2f}", round(r.ratio_top, 2) == best_ratio[e])} & {test}'

    for g, ms in groups:
        lines.append(r'\multicolumn{' + str(1 + 3 * len(metrics)) + r'}{l}{\textit{' + g + r'}}\\')
        for m in ms:
            lines.append(r'\quad ' + tex_name(m) + ''.join(cells(m, e) for e in metrics) + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    return '\n'.join(lines)


def ece_bins_latex(df, groups, tier, bins=(10, 15, 20, 30)):
    """pairwise comparison against the strongest native under the class-wise ECE with different numbers of bins"""
    methods = [m for _, ms in groups for m in ms]
    adapted = groups[2][1] + groups[3][1]
    cmps = {b: compare_to_natives(df, 'ece_cw' if b == 15 else f'ece_cw{b}', methods, groups[1][1], tier,
                                  baselines=groups[0][1]) for b in bins}
    tops = {b: c.loc[adapted, 'top'].mode()[0] for b, c in cmps.items()}
    lines = [r'\begin{tabular}{l|' + '|'.join('rc' for _ in bins) + r'}\toprule',
             'Bins & ' + ' & '.join(r'\multicolumn{2}{c' + ('|' if i < len(bins) - 1 else '') + '}{' + str(b) +
                                    r' (vs.\ ' + tex_name(tops[b]) + ')}' for i, b in enumerate(bins)) + r'\\',
             'Method & ' + ' & '.join('ratio & test' for _ in bins) + r'\\\midrule']
    for g, ms in groups[2:]:
        lines.append(r'\multicolumn{' + str(1 + 2 * len(bins)) + r'}{l}{\textit{' + g + r'}}\\')
        for m in ms:
            lines.append(r'\quad ' + tex_name(m) + ''.join(_extra_cells(cmps[b].loc[m], tops[b]) for b in bins) + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------------------------------------------
# transfer of quality across tasks
# ---------------------------------------------------------------------------------------------------------------

def transfer_families():
    """(name, source task, source error, source methods, adapted-method pattern, target task); for CAP->X the
    source error is that of the CAP method applied per decision region (task cap_region), as the reductions use it"""
    cal, quant, cap = list(calibrators()), list(quantifiers(1)), list(caps(1)) + list(quantifier_based_caps(1))
    return [
        ('Cal$\\to$Quant', 'calibration', 'ece_cw', cal, '{}>Quant', 'quantification'),
        ('Cal$\\to$CAP', 'calibration', 'ece_top', cal, '{}>CAP', 'cap'),
        ('Quant$\\to$Cal', 'quantification', 'ae', quant, '{}>Cal(KDE)', 'calibration'),  # density form
        ('Quant$\\to$CAP', 'quantification', 'ae', quant, '{}>CAP', 'cap'),
        ('CAP$\\to$Quant', 'cap', 'ae', cap, '{}>Quant', 'quantification'),
        ('CAP$\\to$Cal', 'cap', 'ae', cap, '{}>Cal(KDE)', 'calibration'),  # density form
    ]


def transfer(data):
    """
    within each setup, Spearman correlation, across the source methods, between the (mean) error of the source
    method in its own task and the (mean) error of the adapted method in the target task; positive correlations
    mean that better source methods yield better adapted methods (one-sided sign test across setups)
    """
    rows = []
    for name, src_task, src_err, sources, pattern, tgt_task in transfer_families():
        sdf, tdf = data[src_task][0], data[tgt_task][0]
        if src_task == 'cap' and 'cap_region' in data:
            sdf = data['cap_region']  # the error of the CAP method in the regions where the reductions use it
        S = sdf[sdf.method.isin(sources)].groupby(['dataset', 'classifier', 'method'])[src_err].mean().unstack()
        adapted = {pattern.format(s): s for s in sources}
        T = tdf[tdf.method.isin(adapted)].groupby(['dataset', 'classifier', 'method'])[ERROR[tgt_task]].mean()
        T = T.unstack().rename(columns=adapted)
        common = [s for s in sources if s in S.columns and s in T.columns]
        setups = S.index.intersection(T.index)
        rhos = np.asarray([spearmanr(S.loc[st, common], T.loc[st, common]).statistic for st in setups])
        rhos = rhos[~np.isnan(rhos)]
        npos, nnz = int((rhos > 0).sum()), int((rhos != 0).sum())
        shown = f'{src_err} (per region)' if src_task == 'cap' and 'cap_region' in data else src_err
        rows.append({'family': name, 'sources': len(common), 'source error': shown, 'setups': len(rhos),
                     'mean rho': rhos.mean(), 'median rho': np.median(rhos), 'pos': npos / len(rhos),
                     'p': binomtest(npos, nnz, 0.5, alternative='greater').pvalue})
    return pd.DataFrame(rows)


def transfer_latex(t):
    lines = [r'\begin{tabular}{lrlrrrr}\toprule',
             r'Reduction & \#src & source error & mean $\rho$ & median $\rho$ & $\rho>0$ & $p$ (sign)\\\midrule']
    for _, r in t.iterrows():
        err = r['source error'].replace('_', r'\_')
        lines.append(f"{r['family']} & {r['sources']} & {err} & {r['mean rho']:.2f} & "
                     f"{r['median rho']:.2f} & {100 * r['pos']:.0f}\\% & {r['p']:.1e}" + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    return '\n'.join(lines)


NET_NAME = {'roberta-base': 'RoBERTa', 'basiccnn': 'small CNN', 'resnet18': 'ResNet-18'}


def accuracy_latex():
    """
    appendix: accuracy of each classifier on the whole test set as is (i.i.d., before any resampling), with the
    number of classes and the sizes of the validation and test sets
    """
    esc = lambda d: d.replace('_', r'\_')
    acc = lambda st: 100 * (st.P_test.argmax(axis=1) == st.y_test).mean()
    lines = [r'\begin{tabular}{lrrr|rrr}\toprule',
             r'Dataset & $K$ & $|V|$ & $|T|$ & LR & NB & $k$NN\\\midrule']
    for d in DATASETS:
        sts = [load_setup(d, c) for c in ['lr', 'nb', 'knn']]
        st = sts[0]
        lines.append(f'{esc(d)} & {st.n_classes} & {len(st.y_val)} & {len(st.y_test)} & ' +
                     ' & '.join(f'{acc(x):.1f}' for x in sts) + r'\\')
    lines += [r'\midrule', r'Dataset & $K$ & $|V|$ & $|T|$ & \multicolumn{2}{c}{Network} & Acc.\\\midrule']
    for c, ds in NEURAL.items():
        for d, net in ds.items():
            st = load_setup(d, c)
            lines.append(f'{esc(d)} & {st.n_classes} & {len(st.y_val)} & {len(st.y_test)} & '
                         f'\\multicolumn{{2}}{{c}}{{{NET_NAME[net]}}} & {acc(st):.1f}' + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    return '\n'.join(lines)


def main(repeats):
    acc, tier = classifier_strength(repeats)
    tier_ranges = {t: f'{acc[tier == t].min():.2f}--{acc[tier == t].max():.2f}' for t in TIERS}
    os.makedirs('tables', exist_ok=True)
    data = {}
    for task in ERROR:
        df, methods, groups = load(task, repeats)
        data[task] = (df, methods, groups)
        print(f'\n{task}: {df.groupby(["dataset", "classifier"]).ngroups} complete setups, {len(df)} rows')
        cmp = compare_to_natives(df, ERROR[task], methods, groups[1][1], tier, baselines=groups[0][1])
        print(cmp.drop(columns=[c for c in cmp.columns if c.startswith('win')]).to_string())
        full_table(task, df, methods, groups, cmp, out_dir='./fulltables_mc/')
        if task == 'calibration':  # appendix: prior-ratio (BCTS) vs. density form of Quant->Cal, side by side
            dfv, methods_v, groups_v = load(task, repeats, quant2cal_variants=True)
            cmp_v = compare_to_natives(dfv, ERROR[task], methods_v, groups_v[1][1], tier, baselines=groups_v[0][1])
            full_table(task, dfv, methods_v, groups_v, cmp_v, out_dir='./fulltables_mc/', name='calibration_quant2cal',
                       quant2cal_variants=True)
        if task == 'quantification':  # robustness: relative absolute error (appendix)
            cmp_rae = compare_to_natives(df, 'rae', methods, groups[1][1], tier, baselines=groups[0][1])
            full_table(task, df, methods, groups, cmp_rae, out_dir='./fulltables_mc/', error='rae', name='quantification_rae')
        with open(f'tables/{task}_summary.tex', 'wt') as f:
            if task == 'calibration':  # robustness check: pairwise verdict under the Brier score (proper, unbinned)
                cmp_b = compare_to_natives(df, 'brier', methods, groups[1][1], tier, baselines=groups[0][1])
                f.write(summary_latex(task, df, groups, cmp, tier_ranges, cmp_b, 'Brier'))
                if 'gain_chg' in df.columns:
                    tex, _ = brier_split_latex(df, groups, tier)
                    with open('tables/brier_split.tex', 'wt') as g:
                        g.write(tex)
                    with open('tables/ece_bins.tex', 'wt') as g:
                        g.write(ece_bins_latex(df, groups, tier))
                    with open('tables/calibration_metrics.tex', 'wt') as g:
                        g.write(metrics_latex(df, groups, tier))
            else:
                f.write(summary_latex(task, df, groups, cmp, tier_ranges))
    region_files = glob(join(RESULTS_DIR, f'r{repeats}', 'cap_region', '*.csv'))
    if region_files:
        data['cap_region'] = pd.concat([pd.read_csv(f) for f in region_files], ignore_index=True)
    with open('tables/classifier_accuracy.tex', 'wt') as f:
        f.write(accuracy_latex())
    with open('tables/blocks.tex', 'wt') as f:  # robustness of the tests (pseudoreplication; appendix)
        f.write(blocks_latex(data, tier))
    with open('tables/ci.tex', 'wt') as f:  # effect sizes with cluster-bootstrap CIs (appendix)
        f.write(ci_latex(data, tier))
    t = transfer(data)
    print('\n', t.round(3).to_string(index=False))
    with open('tables/transfer.tex', 'wt') as f:
        f.write(transfer_latex(t))
    print(pd.DataFrame({'acc': acc, 'tier': tier}).groupby('tier', observed=True).acc.agg(['size', 'min', 'max']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=REPEATS)
    main(parser.parse_args().repeats)
