"""Project 1: how much does motor-imagery accuracy drop on unseen people?"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from neurolib import bci
from neurolib.common import banner, boot_ci

SCHEMES = {"random_trials": "Random trials\n(same people in train and test)",
           "unseen_people": "Unseen people", "within_person": "Own data only\n(leave one run out)"}
DECODERS = {"CSP + LDA": bci.csp_lda, "Tangent space + LR": bci.tangent_lr}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--subjects", type=int, default=109, help="use subjects 1..N")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    X, Y, S, R = [], [], [], []
    for s in range(1, args.subjects + 1):
        if s in bci.EXCLUDE:
            continue
        for data, names, events, run in bci.load_runs(s, args.data_dir):
            ep, y = bci.epochs(bci.bandpass(data, 8, 30), events)
            X.append(bci.covariances(ep)); Y.append(y)
            S.append(np.full(len(y), s)); R.append(np.full(len(y), run))
        print(f"loaded subject {s}", flush=True)
    X, Y, S, R = map(np.concatenate, (X, Y, S, R))

    rows = []
    for dname, dec in DECODERS.items():
        for scheme in SCHEMES:
            print(f"{dname}: {scheme}", flush=True)
            for s, acc in bci.evaluate(X, Y, S, R, scheme, dec).items():
                rows.append({"decoder": dname, "scheme": scheme, "subject": s, "accuracy": acc})
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_subject_accuracy.csv", index=False)

    lines = [f"# BCI honesty audit", "", banner(args.data_dir) +
             f"{df.subject.nunique()} subjects, {len(Y)} imagined left/right fist trials. Chance is about 50%.", "",
             "| Decoder | Split | Mean accuracy | 95% CI |", "|---|---|---|---|"]
    for dname in DECODERS:
        wide = df[df.decoder == dname].pivot(index="subject", columns="scheme", values="accuracy")
        for scheme in SCHEMES:
            m, lo, hi = boot_ci(wide[scheme])
            lines.append(f"| {dname} | {scheme} | {m:.1%} | {lo:.1%} to {hi:.1%} |")
        m, lo, hi = boot_ci(wide.random_trials - wide.unseen_people)
        lines.append(f"| {dname} | **drop: random minus unseen** | **{100*m:.1f} points** | {100*lo:.1f} to {100*hi:.1f} |")
    lines += ["", "Intervals resample subjects. Cross-validation folds share training data, so treat them as approximate."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, dname in enumerate(DECODERS):
        stats = [boot_ci(df[(df.decoder == dname) & (df.scheme == s)].accuracy) for s in SCHEMES]
        m = np.array([v[0] for v in stats])
        err = np.array([[v[0] - v[1], v[2] - v[0]] for v in stats]).T
        ax.bar(np.arange(3) + (k - 0.5) * 0.38, m, 0.36, yerr=err, capsize=3, label=dname)
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_xticks(range(3), SCHEMES.values()); ax.set_ylim(0, 1); ax.set_ylabel("accuracy")
    ax.set_title(banner(args.data_dir) or "Same data, different test split"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "accuracy.png", dpi=150); plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
