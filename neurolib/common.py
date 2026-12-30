"""Downloading, stamping of synthetic runs, and small statistics helpers."""
import os
import time
import urllib.request
from pathlib import Path
import numpy as np

# PhysioNet publishes the same open data on an S3 mirror, which is usually much faster.
BASES = ["https://physionet-open.s3.amazonaws.com/{db}/1.0.0/", "https://physionet.org/files/{db}/1.0.0/"]


def download(urls, dest, tries=3):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    errors = []
    for attempt in range(tries):
        for url in urls:
            try:
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, dest)
                return dest
            except Exception as e:  # try the next mirror
                errors.append(f"{url}: {e}")
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("Download failed:\n" + "\n".join(errors[-2:]))


def physionet(db, relpath, data_dir):
    return download([b.format(db=db) + relpath for b in BASES], Path(data_dir) / db / relpath)


def is_synthetic(data_dir):
    return (Path(data_dir) / "SYNTHETIC").exists()


def banner(data_dir):
    return "SYNTHETIC TEST DATA - NOT A REAL RESULT. " if is_synthetic(data_dir) else ""


def boot_ci(values, n=5000, seed=0):
    """Mean and 95% bootstrap interval over subjects."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    means = np.random.default_rng(seed).choice(v, (n, v.size)).mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
