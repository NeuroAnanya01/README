"""Project 2: is the decoder using eye movements and muscle noise?"""
import argparse
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.decomposition import FastICA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from neurolib import bci
from neurolib.common import banner, boot_ci

SCHEMES = ["within_person", "unseen_people"]


def find_artifacts(sources, data, names):
    """Return {component: 'eye' | 'muscle'}. Heuristics; check the counts in the output."""
    ch = {n: data[i] for i, n in enumerate(names)}
    low = lambda x: bci.bandpass(x, 1, 6)
    proxies = [low((ch["FP1"] + ch["FPZ"] + ch["FP2"]) / 3),   # blinks / vertical
               low(ch["F7"] - ch["F8"])]                       # left-right gaze
    flags = {}
    for k, s in enumerate(sources):
        s_low = low(s)
        if max(abs(np.corrcoef(s_low, p)[0, 1]) for p in proxies) > 0.6:
            flags[k] = "eye"
            continue
        f, p = signal.welch(s, bci.FS, nperseg=2 * bci.FS)
        sel = (f >= 7) & (f <= 75) & ~((f > 55) & (f < 65))
        slope = np.polyfit(np.log(f[sel]), np.log(p[sel] + 1e-20), 1)[0]
        if slope > -0.3:          # brain spectra fall with frequency; muscle stays flat or rises
            flags[k] = "muscle"
    return flags


def split_artifacts(runs, n_components):
    """Fit ICA per person (no labels used). Returns raw, cleaned, removed per run, and flag counts."""
    notch_b, notch_a = signal.iirnotch(60, 30, bci.FS)
    prepared = []
    for data, names, events, run in runs:
        x = signal.filtfilt(notch_b, notch_a, bci.bandpass(data, 1, 75), axis=-1)
        prepared.append(x - x.mean(axis=0))          # average reference
    joined = np.concatenate(prepared, axis=1)
    ica = FastICA(n_components=min(n_components, joined.shape[0] - 1), whiten="unit-variance",
                  random_state=0, max_iter=500, tol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sources = ica.fit_transform(joined.T).T
    flags = find_artifacts(sources, joined, runs[0][1])
    bad = sorted(flags)
    removed = ica.mixing_[:, bad] @ sources[bad] if bad else np.zeros_like(joined)
    edges = np.cumsum([0] + [p.shape[1] for p in prepared])
    parts = [removed[:, a:b] for a, b in zip(edges[:-1], edges[1:])]
    counts = {k: list(flags.values()).count(k) for k in ("eye", "muscle")}
    return prepared, [p - r for p, r in zip(prepared, parts)], parts, counts


def gaze_features(data, names, events):
    """Frontal time course only: could eye position alone predict left vs right?"""
    ch = {n: data[i] for i, n in enumerate(names)}
    sig = bci.bandpass(np.stack([ch["F7"] - ch["F8"], ch["AF7"] - ch["AF8"], ch["FP1"] + ch["FP2"]]), 0.5, 8)
    ep, y = bci.epochs(sig, events, 0.0, 3.0)
    n_bins = 12
    ep = ep[..., : ep.shape[-1] // n_bins * n_bins]
    feats = ep.reshape(len(ep), 3, n_bins, -1).mean(-1)
    pre = np.stack([sig[:, max(s - bci.FS // 4, 0):s + 1].mean(1) for s, _ in events[: len(ep)]])
    return (feats - pre[:, :, None]).reshape(len(ep), -1), y


def lr(xtr, ytr, xte):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(xtr, ytr).predict(xte)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--subjects", type=int, default=109)
    ap.add_argument("--components", type=int, default=25)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    names_cond = ["raw", "cleaned", "removed_power", "removed_timecourse", "frontal_timecourse"]
    X = {c: [] for c in names_cond}
    Y, S, R, counts = [], [], [], []
    for s in range(1, args.subjects + 1):
        if s in bci.EXCLUDE:
            continue
        runs = bci.load_runs(s, args.data_dir)
        raw, cleaned, removed, n = split_artifacts(runs, args.components)
        counts.append({"subject": s, **n})
        for i, (data, names, events, run) in enumerate(runs):
            for cond, sig in (("raw", raw[i]), ("cleaned", cleaned[i]), ("removed_power", removed[i])):
                ep, y = bci.epochs(sig, events)
                X[cond].append(bci.covariances(ep))
            g, y = gaze_features(data, names, events)
            X["frontal_timecourse"].append(g)
            X["removed_timecourse"].append(gaze_features(removed[i], names, events)[0])
            Y.append(y); S.append(np.full(len(y), s)); R.append(np.full(len(y), run))
        print(f"subject {s}: removed {n['eye']} eye and {n['muscle']} muscle components", flush=True)
    X = {c: np.concatenate(v) for c, v in X.items()}
    Y, S, R = map(np.concatenate, (Y, S, R))
    pd.DataFrame(counts).to_csv(out / "components_removed.csv", index=False)

    rows = []
    for cond in names_cond:
        dec = lr if cond.endswith("timecourse") else bci.csp_lda
        for scheme in SCHEMES:
            print(f"{cond}: {scheme}", flush=True)
            for s, acc in bci.evaluate(X[cond], Y, S, R, scheme, dec).items():
                rows.append({"condition": cond, "scheme": scheme, "subject": s, "accuracy": acc})
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_subject_accuracy.csv", index=False)

    mean_counts = pd.DataFrame(counts)[["eye", "muscle"]].mean()
    lines = ["# Artifact or brain?", "", banner(args.data_dir) +
             f"{df.subject.nunique()} subjects, broadband 1-75 Hz. Average ICA components removed: "
             f"{mean_counts.eye:.1f} eye, {mean_counts.muscle:.1f} muscle.", "",
             "| Input | Split | Accuracy | 95% CI |", "|---|---|---|---|"]
    stats = {}
    for cond in names_cond:
        for scheme in SCHEMES:
            sub = df[(df.condition == cond) & (df.scheme == scheme)]
            stats[cond, scheme] = boot_ci(sub.accuracy)
            m, lo, hi = stats[cond, scheme]
            lines.append(f"| {cond} | {scheme} | {m:.1%} | {lo:.1%} to {hi:.1%} |")
    lines += ["", "## Reading it"]
    for scheme in SCHEMES:
        wide = df[df.scheme == scheme].pivot(index="subject", columns="condition", values="accuracy")
        m, lo, hi = boot_ci(wide.raw - wide.cleaned)
        lines.append(f"- {scheme}: cleaning changed accuracy by {-100*m:+.1f} points "
                     f"(drop raw minus cleaned: 95% CI {100*lo:.1f} to {100*hi:.1f}).")
        for cond, what in (("removed_power", "power in the removed artifact signal"),
                           ("removed_timecourse", "the time course of the removed signal (frontal channels)"),
                           ("frontal_timecourse", "the raw frontal time course")):
            lo_c = stats[cond, scheme][1]
            lines.append(f"  - {what}: {'above' if lo_c > 0.5 else 'not clearly above'} chance.")
    lines += ["", "ICA is imperfect: the removed signal can contain some brain activity, and cleaned data can "
              "keep some artifact. Power features ignore the sign of a voltage, so left and right gaze can look "
              "identical to them; the time-course rows are the test for gaze direction. Frontal channels also pick up frontal brain activity. The task shows a "
              "target on the left or right of the screen, so gaze shifts are a plausible confound."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for k, scheme in enumerate(SCHEMES):
        m = np.array([stats[c, scheme][0] for c in names_cond])
        err = np.array([[stats[c, scheme][0] - stats[c, scheme][1], stats[c, scheme][2] - stats[c, scheme][0]]
                        for c in names_cond]).T
        ax.bar(np.arange(len(names_cond)) + (k - 0.5) * 0.38, m, 0.36, yerr=err, capsize=3, label=scheme)
    ax.axhline(0.5, color="grey", ls="--", lw=1); ax.set_ylim(0, 1)
    ax.set_xticks(range(len(names_cond)), names_cond); ax.set_ylabel("accuracy")
    ax.set_title(banner(args.data_dir) or "What is the decoder reading?"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "artifact_audit.png", dpi=150); plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
