"""Loading and decoding for the PhysioNet EEG Motor Movement/Imagery dataset."""
import numpy as np
from scipy import linalg, signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import physionet
from .edf import read_edf

RUNS = (4, 8, 12)              # imagined left fist (T1) vs right fist (T2)
EXCLUDE = {88, 92, 100}        # recorded with different timing / sampling rate
FS = 160


def clean_name(label):
    return label.replace(".", "").upper()


def load_runs(subject, data_dir):
    """List of (data[channels, samples], names, [(onset_sample, label)], run)."""
    out = []
    for run in RUNS:
        rel = f"S{subject:03d}/S{subject:03d}R{run:02d}.edf"
        rec = read_edf(physionet("eegmmidb", rel, data_dir))
        names = [clean_name(l) for l in rec["signals"]]
        fs = next(iter(rec["fs"].values()))
        if round(fs) != FS:
            raise ValueError(f"{rel}: expected {FS} Hz, got {fs}")
        data = np.stack(list(rec["signals"].values())).astype(float)
        events = [(int(round(on * fs)), int(text == "T2")) for on, _, text in rec["annotations"]
                  if text in ("T1", "T2")]
        out.append((data, names, events, run))
    return out


def bandpass(x, lo, hi, order=4):
    sos = signal.butter(order, [lo, hi], "bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def epochs(data, events, tmin=0.5, tmax=3.5):
    a, b = int(tmin * FS), int(tmax * FS)
    keep = [(s, y) for s, y in events if s + b <= data.shape[1]]
    return np.stack([data[:, s + a:s + b] for s, _ in keep]), np.array([y for _, y in keep])


def covariances(ep, shrink=0.05):
    ep = ep - ep.mean(axis=-1, keepdims=True)
    c = np.einsum("tcs,tds->tcd", ep, ep) / ep.shape[-1]
    n = c.shape[-1]
    tr = np.trace(c, axis1=1, axis2=2)[:, None, None] / n
    tr = np.maximum(tr, 1e-12)
    return (1 - shrink) * c / tr + shrink * np.eye(n)


def csp_lda(c_train, y_train, c_test, k=3):
    a, b = c_train[y_train == 0].mean(0), c_train[y_train == 1].mean(0)
    _, v = linalg.eigh(a, a + b)
    w = np.concatenate([v[:, :k], v[:, -k:]], axis=1).T
    feats = lambda c: np.log(np.einsum("ij,tjk,ik->ti", w, c, w))
    return LinearDiscriminantAnalysis().fit(feats(c_train), y_train).predict(feats(c_test))


def tangent_lr(c_train, y_train, c_test):
    """Riemannian-style tangent space (log-Euclidean reference) + logistic regression."""
    def fn(m, f):
        w, v = np.linalg.eigh(m)
        return (v * f(np.maximum(w, 1e-10))[..., None, :]) @ np.swapaxes(v, -1, -2)
    ref = fn(fn(c_train, np.log).mean(0), np.exp)
    white = fn(ref, lambda w: 1 / np.sqrt(w))
    i, j = np.triu_indices(c_train.shape[-1])
    scale = np.where(i == j, 1.0, np.sqrt(2))
    vec = lambda c: fn(white @ c @ white, np.log)[:, i, j] * scale
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
    return model.fit(vec(c_train), y_train).predict(vec(c_test))


def splits(scheme, y, subj, run, n_folds=10, seed=0):
    """Yield (train_idx, test_idx) for the three evaluation schemes."""
    idx = np.arange(len(y))
    if scheme == "random_trials":
        yield from StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(idx, y)
    elif scheme == "unseen_people":
        yield from GroupKFold(min(n_folds, len(np.unique(subj)))).split(idx, y, subj)
    elif scheme == "within_person":
        for s in np.unique(subj):
            own = idx[subj == s]
            for tr, te in LeaveOneGroupOut().split(own, y[own], run[own]):
                yield own[tr], own[te]
    else:
        raise ValueError(scheme)


def evaluate(x, y, subj, run, scheme, decoder, n_folds=10):
    """Per-subject accuracy {subject: acc}."""
    pred = np.full(len(y), -1)
    for tr, te in splits(scheme, y, subj, run, n_folds):
        pred[te] = decoder(x[tr], y[tr], x[te])
    return {int(s): float((pred[subj == s] == y[subj == s]).mean()) for s in np.unique(subj)}
