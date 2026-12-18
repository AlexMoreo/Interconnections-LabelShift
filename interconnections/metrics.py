import numpy as np
import quapy as qp

N_BINS = 15


def _ece_binary(conf, correct, n_bins=N_BINS):
    """expected calibration error of confidence scores w.r.t. binary outcomes (equal-width bins)"""
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.
    for b in np.unique(bins):
        sel = bins == b
        ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return ece


def ece_classwise(P, y, n_bins=N_BINS):
    """class-wise ECE: average over classes of the one-vs-rest ECE of P[:, k]"""
    return np.mean([_ece_binary(P[:, k], (y == k).astype(float), n_bins) for k in range(P.shape[1])])


def ece_toplabel(P, y, n_bins=N_BINS):
    """confidence (top-label) ECE: calibration of the max probability w.r.t. the correctness of the argmax"""
    return _ece_binary(P.max(axis=1), (P.argmax(axis=1) == y).astype(float), n_bins)


def brier(P, y):
    """multiclass Brier score: mean squared distance between posteriors and one-hot labels"""
    return np.mean(np.sum((P - np.eye(P.shape[1])[y]) ** 2, axis=1))


def calibration_errors(P, y, P_uncal):
    """
    ECEs (main: 15 bins; class-wise also with 10/20/30 bins, robustness to the binning), Brier score, accuracy of the
    argmax of the calibrated posteriors, and the split of the Brier gain over the uncalibrated posteriors into the part
    due to the instances whose argmax the calibrator changed (gain_chg) and the rest (gain_same), both normalised by n:
    brier = brier(P_uncal) - gain_same - gain_chg
    """
    b = np.sum((P - np.eye(P.shape[1])[y]) ** 2, axis=1)
    b0 = np.sum((P_uncal - np.eye(P.shape[1])[y]) ** 2, axis=1)
    chg = P.argmax(axis=1) != P_uncal.argmax(axis=1)
    return {'ece_cw': ece_classwise(P, y), 'ece_top': ece_toplabel(P, y), 'brier': b.mean(),
            **{f'ece_cw{nb}': ece_classwise(P, y, nb) for nb in (10, 20, 30)},
            'acc': (P.argmax(axis=1) == y).mean(), 'frac_chg': chg.mean(),
            'gain_chg': ((b0 - b) * chg).mean(), 'gain_same': ((b0 - b) * ~chg).mean()}


def quantification_errors(true_prev, estim_prev, sample_size):
    return {
        'ae': qp.error.ae(true_prev, estim_prev),
        'rae': qp.error.rae(true_prev, estim_prev, eps=1. / (2 * sample_size)),
    }


def cap_errors(true_acc, estim_acc):
    return {'ae': abs(true_acc - estim_acc)}
