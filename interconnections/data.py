"""
Datasets, classifiers, and the cache of precomputed posteriors.

For each (dataset, classifier): the training set is split 50/50 (stratified) into a proper training
set, used to fit the classifier, and a validation set; test samples are drawn from the test set with
the UPP protocol, with sample size n = SAMPLES_PER_CLASS * K. Only posteriors are stored: validation
posteriors, test posteriors, and the indexes of each test sample.
"""
import os
from dataclasses import dataclass
from os.path import join

import numpy as np
import quapy as qp
from quapy.protocol import UPP
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# UCI multiclass datasets with >=50 instances of the rarest class in validation and test; wine-quality and
# obesity also pass that filter but are excluded since some classifier violates MIN_PREDICTED_PER_CLASS
DATASETS = [
    'academic-success', 'cmc', 'waveform-v1', 'molecular', 'connect-4', 'mhr', 'nursery', 'hcv',
    'satellite', 'dry-bean', 'image_seg', 'digits', 'hand_digits', 'chess',
    'letter', 'isolet',
]

# neural classifiers: logits of networks trained upstream (RoBERTa on text, ResNet-18/a basic CNN on images), fetched
# from Zenodo through QuaPy (>= 0.2.4: fetch_text_embeddings / fetch_image_embeddings); the network was trained on its
# own training split, early-stopped on the validation split; only validation and test logits are used here.
# Selection as for UCI (multiclass; >= 50 instances of the rarest class in validation and test); excluded: imdb, rt
# (binary), trec (rarest test class: 9 instances), cifar100 (K=100: the test set has exactly 100 per class, i.e., the
# whole test set would be one sample; prohibitive for O-LEAP and LasCal)
NEURAL = {
    'roberta': {d: 'roberta-base' for d in ['20newsgroups', 'ag_news', 'dbpedia', 'sst5', 'yahoo_answers', 'yelp']},
    'cnn': {'mnist': 'basiccnn', 'fashionmnist': 'basiccnn', 'cifar10': 'resnet18', 'svhn': 'resnet18',
            'cifar100coarse': 'resnet18'},
}

SAMPLES_PER_CLASS = 100
REPEATS = 100
POSTERIOR_SMOOTHING = 1e-5   # keeps posteriors strictly positive (e.g., k-NN), so logits are finite
MIN_PREDICTED_PER_CLASS = 10  # safe assumption: every class is predicted on validation
CACHE_DIR = './cache/posteriors'


def classifiers():
    return {
        'lr': lambda: LogisticRegression(max_iter=3000),
        'nb': lambda: GaussianNB(),
        'knn': lambda: KNeighborsClassifier(n_neighbors=10),
        # 'mlp': lambda: MLPClassifier(max_iter=500, random_state=0),  # dropped: subsumed by the neural setups
    }


def setups():
    """all (dataset, classifier) pairs: every UCI dataset with every sklearn classifier, plus each neural dataset with
    its own network"""
    pairs = [(d, c) for d in DATASETS for c in classifiers()]
    return pairs + [(d, c) for c, ds in NEURAL.items() for d in ds]


@dataclass
class Setup:
    dataset: str
    classifier: str
    P_val: np.ndarray
    y_val: np.ndarray
    P_test: np.ndarray
    y_test: np.ndarray
    samples: np.ndarray   # (repeats, n) indexes into the test set
    train_prev: np.ndarray

    @property
    def n_classes(self):
        return self.P_val.shape[1]

    @property
    def sample_size(self):
        return self.samples.shape[1]

    def iter_samples(self):
        for idx in self.samples:
            yield self.P_test[idx], self.y_test[idx]

    def check_assumptions(self):
        """returns a list of violated safe assumptions (empty if none)"""
        K = self.n_classes
        y_hat = self.P_val.argmax(axis=1)
        problems = []
        if len(np.unique(self.y_val)) < K:
            problems.append('some class absent from validation')
        n_pred = np.bincount(y_hat, minlength=K)
        if (n_pred < MIN_PREDICTED_PER_CLASS).any():
            problems.append(f'classes predicted < {MIN_PREDICTED_PER_CLASS} times on validation: '
                            f'{np.flatnonzero(n_pred < MIN_PREDICTED_PER_CLASS).tolist()}')
        return problems


def smooth(P, eps=POSTERIOR_SMOOTHING):
    return (P + eps) / (1 + eps * P.shape[1])


def _neural_posteriors(dataset, classifier):
    """softmax of the logits of the network on validation and test; training prevalence of the network's own training
    split (= training+validation minus validation, since QuaPy returns them merged)"""
    from scipy.special import softmax
    fetch = qp.datasets.fetch_text_embeddings if classifier == 'roberta' else qp.datasets.fetch_image_embeddings
    heldout = fetch(dataset, 'logits', heldout_only=True)     # training = validation split
    full = fetch(dataset, 'logits', heldout_only=False)       # training = network training + validation splits
    val, test = heldout.training, heldout.test
    train_counts = full.training.counts() - val.counts()
    train_prev = train_counts / train_counts.sum()
    return (softmax(val.X.astype(float), axis=1), val.y,
            softmax(test.X.astype(float), axis=1), test.y, train_prev)


def load_setup(dataset, classifier, repeats=REPEATS, samples_per_class=SAMPLES_PER_CLASS, cache_dir=CACHE_DIR):
    suffix = '' if samples_per_class == SAMPLES_PER_CLASS else f'_n{samples_per_class}'
    path = join(cache_dir, f'{dataset}__{classifier}__r{repeats}{suffix}.npz')
    if os.path.exists(path):
        d = np.load(path)
        return Setup(dataset, classifier, **{k: d[k] for k in d.files})

    if classifier in NEURAL:
        P_val, y_val, P_test, y_test, train_prev = _neural_posteriors(dataset, classifier)
    else:
        data = qp.datasets.fetch_UCIMulticlassDataset(dataset)
        train, test = data.train_test
        train_prev = train.prevalence()
        train, val = train.split_stratified(0.5, random_state=0)
        h = classifiers()[classifier]().fit(*train.Xy)
        P_val, y_val, P_test, y_test = h.predict_proba(val.X), val.y, h.predict_proba(test.X), test.y

    K = P_val.shape[1]
    test = qp.data.LabelledCollection(np.arange(len(y_test)), y_test, classes=np.arange(K))
    upp = UPP(test, sample_size=samples_per_class * K, repeats=repeats, random_state=0, return_type='index')
    setup = Setup(
        dataset=dataset, classifier=classifier,
        P_val=smooth(P_val), y_val=y_val, P_test=smooth(P_test), y_test=y_test,
        samples=np.vstack(list(upp())), train_prev=train_prev,
    )
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(path, **{k: getattr(setup, k) for k in
                                 ['P_val', 'y_val', 'P_test', 'y_test', 'samples', 'train_prev']})
    return setup
