"""Project 3: predict age from sleep EEG (Sleep-EDF, sleep-cassette study)."""
import argparse
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from neurolib.common import banner, boot_ci, physionet
from neurolib.edf import read_edf

CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]
STAGE = {"Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
         "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM"}
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 11), "sigma": (11, 16), "beta": (16, 30)}


def list_recordings(data_dir):
    """Pairs of (PSG, hypnogram) paths from the dataset's checksum listing."""
    listing = physionet("sleep-edfx", "SHA256SUMS.txt", data_dir).read_text()
    files = re.findall(r"sleep-cassette/(SC4\w+?-(?:PSG|Hypnogram)\.edf)", listing)
    psg = {f[:6]: f for f in files if f.endswith("PSG.edf")}
    hyp = {f[:6]: f for f in files if f.endswith("Hypnogram.edf")}
    return [(k, psg[k], hyp[k]) for k in sorted(psg) if k in hyp]


def spindle_density(x, fs, n2_mask_samples):
    """Events per minute of N2: 11-16 Hz envelope above 3x its N2 median for 0.5-2 s."""
    sos = signal.butter(4, [11, 16], "bandpass", fs=fs, output="sos")
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x), N=2 ** int(np.ceil(np.log2(len(x))))))[: len(x)]
    env = np.convolve(env, np.ones(int(0.2 * fs)) / int(0.2 * fs), "same")
    if n2_mask_samples.sum() < fs * 60:
        return np.nan
    above = (env > 3 * np.median(env[n2_mask_samples])) & n2_mask_samples
    d = np.diff(np.r_[0, above.astype(np.int8), 0])
    length = (np.where(d == -1)[0] - np.where(d == 1)[0]) / fs
    return float(((length >= 0.5) & (length <= 2)).sum() / (n2_mask_samples.sum() / fs / 60))


def features(psg_path, hyp_path):
    rec = read_edf(psg_path, channels=CHANNELS)
    hyp = read_edf(hyp_path)["annotations"]
    age = re.search(r"(\d+)\s*yr", rec["patient"])
    if not age:
        raise ValueError(f"No age in EDF header {rec['patient']!r} ({psg_path})")
    fs = rec["fs"][CHANNELS[0]]
    step = int(30 * fs)
    n = len(rec["signals"][CHANNELS[0]]) // step
    stages = np.array(["?"] * n, dtype=object)
    for onset, dur, text in hyp:
        a = int(round(onset / 30))
        stages[a:a + int(round(dur / 30))] = STAGE.get(text, "?")
    asleep = np.flatnonzero(np.isin(stages, ["N1", "N2", "N3", "REM"]))
    if asleep.size < 60:
        raise ValueError(f"Less than 30 min of sleep in {psg_path}")
    lo, hi = max(asleep[0] - 60, 0), min(asleep[-1] + 61, n)     # 30 min either side
    st = stages[lo:hi]
    sleep = np.isin(st, ["N1", "N2", "N3", "REM"])
    first, last = np.flatnonzero(sleep)[[0, -1]]
    out = {"age": int(age.group(1)),
           "arch.total_sleep_min": sleep.sum() / 2,
           "arch.efficiency": sleep[first:last + 1].mean(),
           "arch.wake_after_onset_min": (st[first:last + 1] == "W").sum() / 2,
           "arch.transitions_per_h": (st[first:last + 1][1:] != st[first:last + 1][:-1]).sum() / ((last - first + 1) / 120)}
    for s in ["N1", "N2", "N3", "REM"]:
        out[f"arch.frac_{s}"] = (st == s).sum() / sleep.sum()
    rem = np.flatnonzero(st == "REM")
    out["arch.rem_latency_min"] = (rem[0] - first) / 2 if rem.size else np.nan

    for ch in CHANNELS:
        short = ch.split()[1]
        x = rec["signals"][ch][lo * step:hi * step].astype(float)
        ep = x.reshape(-1, step)
        f, p = signal.welch(ep, fs, nperseg=int(4 * fs), axis=-1)
        good = np.ptp(ep, axis=1) < 1000                        # drop gross artifacts
        for s in ["W", "N1", "N2", "N3", "REM"]:
            m = (st == s) & good
            if m.sum() < 4:
                vals = {b: np.nan for b in BANDS}; total = np.nan
            else:
                mean = np.median(p[m], axis=0)
                total = mean[(f >= 0.5) & (f < 30)].sum()
                vals = {b: mean[(f >= a) & (f < z)].sum() / total for b, (a, z) in BANDS.items()}
            for b, v in vals.items():
                out[f"{short}.{s}.{b}"] = v
            out[f"{short}.{s}.log_power"] = np.log10(total) if np.isfinite(total) else np.nan
        sos = signal.butter(4, [0.5, 2], "bandpass", fs=fs, output="sos")
        slow = signal.sosfiltfilt(sos, x).reshape(-1, step)
        n3 = (st == "N3") & good
        out[f"{short}.slow_wave_amp"] = float(np.median(slow[n3].std(axis=1))) if n3.any() else np.nan
        out[f"{short}.spindles_per_min"] = spindle_density(x, fs, np.repeat((st == "N2") & good, step))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--max-recordings", type=int, default=0, help="0 = all (several GB of downloads)")
    ap.add_argument("--keep-raw", action="store_true", help="keep PSG files after extracting features")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    recs = list_recordings(args.data_dir)
    if args.max_recordings:
        # spread the subset across subjects
        recs = sorted(recs, key=lambda r: (r[0][5], r[0]))[: args.max_recordings]
    rows = []
    cache = out / ("features_synthetic.csv" if banner(args.data_dir) else "features.csv")
    done = pd.read_csv(cache).set_index("recording").to_dict("index") if cache.exists() else {}
    for i, (rid, psg, hyp) in enumerate(recs, 1):
        if rid in done:
            rows.append({"recording": rid, **done[rid]})
            continue
        pp = physionet("sleep-edfx", "sleep-cassette/" + psg, args.data_dir)
        hp = physionet("sleep-edfx", "sleep-cassette/" + hyp, args.data_dir)
        try:
            rows.append({"recording": rid, "subject": rid[3:5], **features(pp, hp)})
        except ValueError as e:
            print("skipped:", e)
            continue
        finally:
            if not args.keep_raw and not banner(args.data_dir):
                pp.unlink(missing_ok=True)
        pd.DataFrame(rows).to_csv(cache, index=False)
        print(f"{i}/{len(recs)} {rid}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)

    X = df.drop(columns=["recording", "subject", "age"]).dropna(axis=1, how="all")
    y, groups = df.age.to_numpy(float), df.subject.astype(str).to_numpy()   # both nights stay together
    family = {c: (c.split(".")[0] if c.startswith("arch") else
                  c.split(".")[-1] if c.split(".")[-1] not in ("log_power",) else "log_power") for c in X}
    models = {
        "predict the mean": None,
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-1, 4, 20))),
        "random forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestRegressor(400, max_features=0.33, random_state=0, n_jobs=-1)),
    }
    preds = {m: np.zeros(len(y)) for m in models}
    importance = {c: 0.0 for c in X}
    group_imp = {g: 0.0 for g in set(family.values())}
    rng = np.random.default_rng(0)
    for tr, te in GroupKFold(min(10, len(set(groups)))).split(X, y, groups):
        for name, model in models.items():
            if model is None:
                preds[name][te] = y[tr].mean()
                continue
            preds[name][te] = model.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        rf = models["random forest"]
        base = np.abs(preds["random forest"][te] - y[te]).sum()

        def cost(cols):
            total = 0.0
            for _ in range(5):
                shuffled = X.iloc[te].copy()
                order = rng.permutation(len(te))
                shuffled[cols] = shuffled[cols].to_numpy()[order]
                total += np.abs(rf.predict(shuffled) - y[te]).sum() - base
            return total / 5 / len(y)
        for c in X:
            importance[c] += cost([c])
        for g in group_imp:
            group_imp[g] += cost([c for c in X if family[c] == g])

    lines = ["# Brain age from sleep", "", banner(args.data_dir) +
             f"{len(df)} recordings from {df.subject.nunique()} people, ages {y.min():.0f}-{y.max():.0f}. "
             "Both nights of a person are always in the same fold.", "",
             "| Model | Mean absolute error (years) | 95% CI | r |", "|---|---|---|---|"]
    for name, p in preds.items():
        err = pd.Series(np.abs(p - y)).groupby(groups).mean()
        m, lo, hi = boot_ci(err)
        r = "-" if name == "predict the mean" else f"{np.corrcoef(p, y)[0, 1]:.2f}"
        lines.append(f"| {name} | {m:.1f} | {lo:.1f} to {hi:.1f} | {r} |")
    imp = pd.Series(importance).sort_values(ascending=False)
    gimp = pd.Series(group_imp).sort_values(ascending=False)
    imp.to_csv(out / "feature_importance.csv", header=["mae_increase_years"])
    lines += ["", "## What drives the forest's estimate", "Error increase when a whole feature family is shuffled:", ""]
    lines += [f"- {g}: +{v:.2f} years" for g, v in gimp.head(6).items()]
    lines += ["", "Importance shows what the model uses, not what causes ageing. Models like this pull estimates "
              "toward the average age, so young people look older and old people younger. Do not read one "
              "person's gap as a health measure."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    pd.DataFrame({"recording": df.recording, "age": y, **preds}).to_csv(out / "predictions.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y, preds["random forest"], s=18, alpha=0.7)
    axes[0].plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=1)
    axes[0].set_xlabel("true age"); axes[0].set_ylabel("predicted age (held-out people)")
    top = imp.head(12)[::-1]
    axes[1].barh(top.index, top.values); axes[1].set_xlabel("MAE increase when shuffled (years)")
    fig.suptitle(banner(args.data_dir) or "Brain age from sleep EEG")
    fig.tight_layout(); fig.savefig(out / "brain_age.png", dpi=150); plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
