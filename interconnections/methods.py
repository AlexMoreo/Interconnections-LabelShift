"""
Registry of the methods evaluated for each task: native methods plus those obtained via reductions.
Each entry maps a name to a zero-argument factory (methods are fitted anew for each setup).

Naming: native methods keep their usual name; reduced methods are named `Origin>Task`, e.g.,
`KDEy>CAP` is the CAP method obtained from the KDEy quantifier.
"""
from quapy.method.aggregative import CC, ACC, EMQ, KDEyML, RLLS, BBSEsoft

from interconnections.natives import *
from interconnections.reductions import *


def calibrators():
    return {
        'Uncal': lambda: Uncalibrated(),
        'TS': lambda: TemperatureScaling(bias=False),
        'BCTS': lambda: TemperatureScaling(bias=True),
        'LasCal': lambda: Memoized('LasCal', LasCal()),  # expensive and transductive: computed once per sample
        'LS-Bin': lambda: LSBinning(QuaPyQuantifier(BBSEsoft)),
    }


def quantifiers(sample_size):
    return {
        'CC': lambda: QuaPyQuantifier(CC),
        'ACC': lambda: QuaPyQuantifier(ACC),  # replaces PACC, which coincides with RLLS (soft) except when ill-conditioned
        'RLLS': lambda: QuaPyQuantifier(RLLS),
        'EMQ': lambda: QuaPyQuantifier(EMQ, calib='bcts', exact_train_prev=False),  # EM on BCTS-recalibrated posteriors
        'KDEy': lambda: KDEyGS(sample_size),  # bandwidth by GridSearchQ on validation (was the default 0.1)
    }


def caps(sample_size):
    return {
        'Naive': lambda: NaiveCAP(),
        'AC': lambda: AC(),
        'ATC': lambda: ATC(),
        'DoC': lambda: DoC(sample_size=sample_size),
        'COTT': lambda: COTT(),  # the thresholded variant of COT, recommended by the authors (results renamed from COT)
    }


# native CAP methods whose regional accuracies come from one global fit (DoC: regressions on the region slices of
# global UPP samples) rather than from one copy per region
GLOBAL_REGIONS = {'DoC'}


def stratified(name, c):
    """the stratified CAP->Quant for the native CAP method `name` (factory `c`)"""
    return CAP2QuantGlobal(c) if name in GLOBAL_REGIONS else CAP2Quant(c)


def quantifier_based_caps(sample_size):
    """native CAP methods built on a quantifier; as sources of CAP->X they provide the regional accuracies from one
    global model (CAP2QuantGlobal) instead of one copy per region"""
    # Q-COTT: the target prior estimate plugged into COTT (the COT variant we report), following Q-COT (cap-ml, on COT);
    # Q-COT results kept on disk, not reported
    return {'Q-COTT': lambda: QCOTT(KDEyGS(sample_size)), 'O-LEAP': lambda: OLEAP(KDEyGS(sample_size))}


def calibration_methods(sample_size):
    methods = dict(calibrators())
    for qname, q in quantifiers(sample_size).items():
        methods[f'{qname}>Cal'] = lambda q=q: Quant2CalPriorRatio(q())
        methods[f'{qname}>Cal(KDE)'] = lambda q=q: Quant2CalDensity(q())
        # prior ratio on the raw source posteriors (Saerens et al., 2002, without BCTS): appendix ablation
        methods[f'{qname}>Cal(raw)'] = lambda q=q: Quant2CalPriorRatio(q(), source_calibrator_factory=Uncalibrated)
    for cname, c in caps(sample_size).items():
        methods[f'{cname}>Cal'] = lambda c=c, cname=cname: Quant2CalPriorRatio(stratified(cname, c))
        methods[f'{cname}>Cal(KDE)'] = lambda c=c, cname=cname: Quant2CalDensity(stratified(cname, c))
    for cname, c in quantifier_based_caps(sample_size).items():  # regional accuracies from the global model
        methods[f'{cname}>Cal(KDE)'] = lambda c=c: Quant2CalDensity(CAP2QuantGlobal(c))
    # MLPE (no-shift quantifier) as a source: the density form becomes the shift-unaware Nadaraya-Watson map
    # (ablation: map vs prior estimate); the prior-ratio form should coincide with BCTS (identity check)
    methods['MLPE>Cal(KDE)'] = lambda: Quant2CalDensity(MLPE())
    methods['MLPE>Cal'] = lambda: Quant2CalPriorRatio(MLPE())
    return methods


def quantification_methods(sample_size):
    methods = dict(quantifiers(sample_size))
    methods['MLPE'] = lambda: MLPE()  # trivial baseline (not a source of the Quant->X families)
    for cname, c in calibrators().items():
        methods[f'{cname}>Quant'] = lambda c=c: Cal2Quant(c())
    for cname, c in caps(sample_size).items():
        methods[f'{cname}>Quant'] = lambda c=c, cname=cname: stratified(cname, c)
    for cname, c in quantifier_based_caps(sample_size).items():  # regional accuracies from the global model
        methods[f'{cname}>Quant'] = lambda c=c: CAP2QuantGlobal(c)
    return methods


def cap_methods(sample_size):
    methods = {**caps(sample_size), **quantifier_based_caps(sample_size)}
    for cname, c in calibrators().items():
        methods[f'{cname}>CAP'] = lambda c=c: Cal2CAP(c())
    for qname, q in quantifiers(sample_size).items():
        methods[f'{qname}>CAP'] = lambda q=q: Quant2CAP(q())
    methods['MLPE>CAP'] = lambda: Quant2CAP(MLPE())  # should coincide with Naive (identity check)
    return methods


def cap_region_methods(sample_size):
    """the CAP methods applied per decision region, as used by the CAP->X reductions (error measured per region)"""
    return {**{name: lambda c=c, name=name: stratified(name, c) for name, c in caps(sample_size).items()},
            **{name: lambda c=c: CAP2QuantGlobal(c) for name, c in quantifier_based_caps(sample_size).items()}}


TASKS = {
    'calibration': calibration_methods,
    'quantification': quantification_methods,
    'cap': cap_methods,
    'cap_region': cap_region_methods,
}
