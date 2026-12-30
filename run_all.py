"""Run projects 1-4 on the real data.   python run_all.py --quick   (small subset first)
                                        python run_all.py           (everything, hours)"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="10 EEG subjects, 30 sleep recordings, 1 brain donor")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    q = args.quick
    jobs = {
        "01_bci_honesty_audit": ["--subjects", "10"] if q else [],
        "02_artifact_or_brain": ["--subjects", "10"] if q else [],
        "03_sleep_brain_age": ["--max-recordings", "30"] if q else [],
        "04_gut_brain_gene_map": ["--donors", "9861"] if q else [],
    }
    failed = []
    for name, extra in jobs.items():
        print(f"\n===== {name} =====", flush=True)
        out = ROOT / name / ("results_quick" if q else "results")
        code = subprocess.call([sys.executable, str(ROOT / name / "run.py"), "--data-dir", args.data_dir,
                                "--out", str(out), *extra])
        if code:
            failed.append(name)
    print("\nFailed: " + ", ".join(failed) if failed else "\nAll four finished.")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
