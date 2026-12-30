"""End-to-end checks on synthetic data:  python tests/test_pipelines.py"""
import subprocess
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import numpy as np
import pandas as pd
import make_synthetic
from neurolib.edf import read_edf, write_edf


def run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        x = np.sin(np.arange(1000) / 7) * 50
        write_edf(tmp / "a.edf", {"C3..": x}, {"C3..": 100}, patient="X F X Female_33yr",
                  annotations=[(1.5, 2, "T1"), (6, 0, "T2")])
        rec = read_edf(tmp / "a.edf")
        assert np.abs(rec["signals"]["C3.."] - x).max() < 0.01 and rec["fs"]["C3.."] == 100
        assert [a for a in rec["annotations"]] == [(1.5, 2.0, "T1"), (6.0, 0.0, "T2")]
        assert "33yr" in rec["patient"]

        data = tmp / "data"
        make_synthetic.make(data)
        run("01_bci_honesty_audit/run.py", "--data-dir", data, "--out", tmp / "p1", "--subjects", 6)
        d = pd.read_csv(tmp / "p1/per_subject_accuracy.csv")
        acc = d.groupby(["decoder", "scheme"]).accuracy.mean()
        assert acc["CSP + LDA"].min() > 0.9, "planted mu rhythm not decoded"
        # tangent space has ~1000 features, so with 30 trials per person it is expected to be weaker
        assert acc["Tangent space + LR", "unseen_people"] > 0.7

        run("02_artifact_or_brain/run.py", "--data-dir", data, "--out", tmp / "p2", "--subjects", 6)
        d = pd.read_csv(tmp / "p2/per_subject_accuracy.csv").groupby(["condition", "scheme"]).accuracy.mean()
        assert d["frontal_timecourse", "unseen_people"] > 0.9, "planted eye movement not found"
        assert d["removed_timecourse", "unseen_people"] > 0.9, "ICA did not capture the planted eye movement"
        assert d["cleaned", "unseen_people"] > 0.7, "cleaning destroyed the planted brain signal"

        run("03_sleep_brain_age/run.py", "--data-dir", data, "--out", tmp / "p3")
        d = pd.read_csv(tmp / "p3/predictions.csv")
        assert len(d) == 14 and np.abs(d["random forest"] - d.age).mean() < np.abs(d["predict the mean"] - d.age).mean()

        run("04_gut_brain_gene_map/run.py", "--data-dir", data, "--out", tmp / "p4", "--donors", "9861", "10021")
        d = pd.read_csv(tmp / "p4/gene_by_region.csv")
        assert d.gene.nunique() == 12 and d.region.nunique() == 18

        for p in ("p1", "p2", "p3", "p4"):
            assert "SYNTHETIC" in (tmp / p / "summary.md").read_text()
            print(f"--- {p}\n" + (tmp / p / "summary.md").read_text())
    print("ALL PIPELINE TESTS PASSED")


if __name__ == "__main__":
    main()
