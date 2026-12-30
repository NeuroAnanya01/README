"""Fit forgetting models to the CSV copied or downloaded from the app.
usage: python fit.py forgetting_data.csv"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sig = lambda x: 1 / (1 + np.exp(-x))


def floor(t, q):
    a = sig(q[0]); c = a * sig(q[1])
    return c + (a - c) * np.exp(-t / np.exp(q[2]))


MODELS = {   # t in minutes; same definitions as index.html
    "Exponential": (lambda t, q: sig(q[0]) * np.exp(-t / np.exp(q[1])), [2, 7]),
    "Power": (lambda t, q: sig(q[0]) * (1 + t / np.exp(q[1])) ** -np.exp(q[2]), [2, 3, -1]),
    "Exponential + floor": (floor, [2, -1, 6]),
    "Logarithmic": (lambda t, q: sig(q[0]) - np.exp(q[1]) * np.log1p(t), [2, -2.5]),
}


def fit(f, start, t, c):
    def nll(q):
        with np.errstate(over="ignore", invalid="ignore"):
            p = np.clip(f(t, q), 1e-6, 1 - 1e-6)
        v = -np.sum(c * np.log(p) + (1 - c) * np.log(1 - p))
        return v if np.isfinite(v) else 1e12
    runs = [minimize(nll, np.r_[start[0], np.array(start[1:]) + s], method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-9}) for s in (-2, 0, 2)]
    return min(runs, key=lambda r: r.fun)


def compare(t, c):
    rows = []
    for name, (f, start) in MODELS.items():
        r = fit(f, start, t, c)
        k, n = len(start), len(t)
        rows.append({"model": name, "nll": r.fun, "params": r.x,
                     "aicc": 2 * r.fun + 2 * k + 2 * k * (k + 1) / max(1, n - k - 1)})
    out = pd.DataFrame(rows).sort_values("aicc").reset_index(drop=True)
    out["delta_aicc"] = out.aicc - out.aicc.min()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    args = ap.parse_args()
    d = pd.read_csv(args.csv).dropna(subset=["elapsed_min", "correct"])
    if len(d) < 16 or d.planned_min.nunique() < 3:
        raise SystemExit("Need at least 16 tests across 3 delays.")
    t, c = d.elapsed_min.to_numpy(float), d.correct.to_numpy(float)
    table = compare(t, c)
    print(table[["model", "nll", "aicc", "delta_aicc"]].to_string(index=False))
    grid = np.logspace(np.log10(0.5), np.log10(t.max() * 1.2), 200)
    for r in table.itertuples():
        plt.plot(grid, np.clip(MODELS[r.model][0](grid, r.params), 0, 1), label=r.model)
    g = d.groupby("planned_min")
    plt.scatter(g.elapsed_min.median(), g.correct.mean(), color="k", zorder=3)
    plt.xscale("log"); plt.ylim(0, 1); plt.xlabel("minutes since study"); plt.ylabel("recall"); plt.legend()
    plt.savefig(Path(args.csv).with_suffix(".png"), dpi=150)


if __name__ == "__main__":
    main()
