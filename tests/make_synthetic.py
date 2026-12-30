"""Write small FAKE datasets in the real file layouts, to test the code without downloads."""
import argparse
import hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from neurolib.edf import write_edf

CH = ("Fc5 Fc3 Fc1 Fcz Fc2 Fc4 Fc6 C5 C3 C1 Cz C2 C4 C6 Cp5 Cp3 Cp1 Cpz Cp2 Cp4 Cp6 Fp1 Fpz Fp2 "
      "Af7 Af3 Afz Af4 Af8 F7 F5 F3 F1 Fz F2 F4 F6 F8 T7 T8 P3 Pz P4 O1 Oz O2").split()


def eeg(root, n_subjects):
    fs, secs = 160, 124
    for s in range(1, n_subjects + 1):
        d = root / "eegmmidb" / f"S{s:03d}"; d.mkdir(parents=True, exist_ok=True)
        for run in (4, 8, 12):
            rng = np.random.default_rng(1000 * s + run)
            x = rng.normal(0, 5, (len(CH), fs * secs))
            t = np.arange(fs * secs) / fs
            events = []
            for k in range(15):
                onset, label = 4 + 8 * k, int(rng.integers(2))
                events.append((onset, 4.1, "T2" if label else "T1"))
                win = (t >= onset) & (t < onset + 4)
                for c, amp in (("C3", 4 if label else 14), ("C4", 14 if label else 4)):   # mu rhythm
                    x[CH.index(c), win] += amp * np.sin(2 * np.pi * 11 * t[win] + rng.uniform(0, 6))
                gaze = (1 if label else -1) * 40 * np.minimum((t[win] - onset) / 0.3, 1)   # eye movement
                x[CH.index("F7"), win] += gaze; x[CH.index("F8"), win] -= gaze
            write_edf(d / f"S{s:03d}R{run:02d}.edf", {f"{c}.": x[i] for i, c in enumerate(CH)},
                      {f"{c}.": fs for c in CH}, annotations=events)


def sleep(root, n_subjects):
    fs, base = 100, root / "sleep-edfx"
    (base / "sleep-cassette").mkdir(parents=True, exist_ok=True)
    listing = []
    for s in range(n_subjects):
        rng = np.random.default_rng(s)
        age = int(25 + 70 * s / max(n_subjects - 1, 1))
        seq = ["W"] * 20 + (["1"] * 4 + ["2"] * 20 + ["3"] * 8 + ["4"] * 6 + ["2"] * 10 + ["R"] * 12) * 3 + ["W"] * 20
        t = np.arange(30 * fs) / fs
        sig = {"1": (6, 6), "2": (13, 8), "3": (1.5, 30), "4": (1, 40), "R": (6, 7), "W": (10, 10)}
        eeg_ = []
        for st in seq:
            f, a = sig[st]
            if st in "34":
                a *= (110 - age) / 80                    # less slow-wave activity with age
            eeg_.append(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) + rng.normal(0, 4, t.size))
        x = np.concatenate(eeg_)
        sid = f"SC4{s:02d}1"
        psg, hyp = f"{sid}E0-PSG.edf", f"{sid}EC-Hypnogram.edf"
        write_edf(base / "sleep-cassette" / psg, {"EEG Fpz-Cz": x, "EEG Pz-Oz": 0.7 * x + rng.normal(0, 3, x.size)},
                  {"EEG Fpz-Cz": fs, "EEG Pz-Oz": fs}, patient=f"X F X Female_{age}yr", record_s=30)
        ann = [(i * 30, 30, f"Sleep stage {st}") for i, st in enumerate(seq)]
        write_edf(base / "sleep-cassette" / hyp, {}, {}, annotations=ann, record_s=1)
        for f in (psg, hyp):
            digest = hashlib.sha256((base / "sleep-cassette" / f).read_bytes()).hexdigest()
            listing.append(f"{digest} sleep-cassette/{f}")
    (base / "SHA256SUMS.txt").write_text("\n".join(listing) + "\n")


def ahba(root, donors):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("gm", Path(__file__).resolve().parents[1] / "04_gut_brain_gene_map" / "run.py")
    gm = module_from_spec(spec); spec.loader.exec_module(gm)
    names = [k for k, _ in gm.REGIONS]
    for d in donors:
        rng = np.random.default_rng(int(d))
        folder = root / "ahba" / f"normalized_microarray_donor{d}"; folder.mkdir(parents=True, exist_ok=True)
        onto = pd.DataFrame({"id": [1] + list(range(10, 10 + len(names))), "name": ["brain"] + names,
                             "structure_id_path": ["/1/"] + [f"/1/{i}/" for i in range(10, 10 + len(names))]})
        onto.to_csv(folder / "Ontology.csv", index=False)
        sid = np.repeat(onto.id[1:].to_numpy(), 5)
        pd.DataFrame({"structure_id": sid}).to_csv(folder / "SampleAnnot.csv", index=False)
        probes = pd.DataFrame({"probe_id": range(100, 100 + len(gm.GENES) + 3),
                               "gene_symbol": list(gm.GENES) + ["OTHER1", "OTHER2", "OTHER3"]})
        probes.to_csv(folder / "Probes.csv", index=False)
        expr = rng.normal(5, 1, (len(probes), len(sid)))
        for name, mat in (("MicroarrayExpression.csv", expr), ("PACall.csv", (expr > 4.5).astype(int))):
            pd.DataFrame(np.column_stack([probes.probe_id, mat])).astype({0: int}).to_csv(
                folder / name, index=False, header=False)


def make(root, n_eeg=6, n_sleep=14):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    (root / "SYNTHETIC").write_text("Fake data for testing code. Never report results from it.\n")
    eeg(root, n_eeg); sleep(root, n_sleep); ahba(root, ["9861", "10021"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("root"); make(ap.parse_args().root)
