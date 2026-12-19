# Interconnections under Label Shift

Code for the paper *"On the Interconnections of Calibration, Quantification, and Classifier Accuracy Prediction under
Label Shift"* (under submission). It reproduces the multiclass label-shift experiments: native
methods for each task (calibration, quantification, classifier accuracy prediction, CAP) against the methods obtained
from the other tasks through the reductions of the paper.

## Installation

Python 3.12; the exact versions used for the paper are pinned in `requirements.txt` (QuaPy 0.2.4, CPU torch).

```bash
conda create -n unify python=3.12
conda activate unify
git clone https://github.com/AlexMoreo/Interconnections-LabelShift.git
cd Interconnections-LabelShift
pip install -r requirements.txt
```

## Data

- **UCI**: 16 multiclass datasets, downloaded automatically through QuaPy, each with logistic regression, naive Bayes
  and k-NN (48 setups).
- **Neural**: logits of networks trained on 6 text datasets (RoBERTa) and 5 image datasets (ResNet-18 or a small
  CNN), 11 setups, downloaded automatically from Zenodo through QuaPy (`qp.datasets.fetch_text_embeddings`,
  `qp.datasets.fetch_image_embeddings`).

Posteriors and test samples are cached in `./cache/posteriors`, results in `./results_mc/` (both git-ignored).

## Reproducing the experiments

```bash
# all methods on all 59 setups (100 test samples of size n = 100K per setup)
python run_label_shift.py --n_jobs 20
# a subset, e.g. for a quick check
python run_label_shift.py --datasets cmc --classifiers lr --tasks cap --repeats 5

# sample-size study (logistic regression only; n = 100K is the main run)
for s in 5 10 25 50 200; do python run_label_shift.py --classifiers lr --samples_per_class $s; done

# tables (tables/*.tex, full tables in fulltables_mc/) and figures (figures/*_mc.pdf)
python tables_label_shift.py
python plot_generation_scripts/gen_err_by_shift_mc.py
python plot_generation_scripts/gen_err_by_samplesize_mc.py
python plot_generation_scripts/gen_transfer_plots_mc.py
```

## Tests

```bash
pytest test_population_reductions.py   # exact population-level check of every reduction lemma (with and without LS)
pytest test_estimators.py                # consistency checks of the finite-sample estimators
```

## Layout

| Path | Content |
|---|---|
| `interconnections/base.py` | interfaces: `Calibrator`, `Quantifier`, `AccuracyPredictor` (all operate on posteriors) |
| `interconnections/natives.py` | native methods (TS, BCTS, LasCal, LS-Bin, QuaPy quantifiers, Naive, ATC, DoC, COT, O-LEAP, ...) |
| `interconnections/reductions.py` | the reductions (Cal→Quant, Quant→Cal, Quant→CAP, CAP→Quant, ...) |
| `interconnections/methods.py` | the pool of methods per task |
| `interconnections/data.py`, `interconnections/metrics.py` | setups, sampling protocol (UPP), error measures |
| `interconnections/population_oracles.py` | exact population-level oracles used by `test_population_reductions.py` |
| `run_label_shift.py`, `tables_label_shift.py` | experiment runner; statistical comparison and LaTeX tables |
| `plot_generation_scripts/` | figures |
| `lascal/` | LaSCal (Popordanoska, Radevski, Tuytelaars, and Blaschko, *LaSCal: Label-Shift Calibration without Target Labels*, NeurIPS 2024), adapted from the authors' code ([label-shift-calibration](https://github.com/tpopordanoska/label-shift-calibration)) |

The code of the previous (binary; covariate and label shift) version of the paper is in
[UnifyingProblems](https://github.com/AlexMoreo/UnifyingProblems).

## License

MIT (see `LICENSE`), except for `lascal/`, which is adapted from the authors' implementation of LasCal
([label-shift-calibration](https://github.com/tpopordanoska/label-shift-calibration)) and remains under its authors'
terms.
