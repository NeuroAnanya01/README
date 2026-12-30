"""Small EDF / EDF+ reader and writer (numpy only), so no extra packages are needed."""
import re
import numpy as np

_FIELDS = [("label", 16), ("transducer", 80), ("unit", 8), ("pmin", 8), ("pmax", 8),
           ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("nsamp", 8), ("reserved", 32)]


def read_edf(path, channels=None):
    """Return dict(patient, signals{label: physical values}, fs{label: Hz}, annotations)."""
    with open(path, "rb") as f:
        head = f.read(256)
        txt = lambda a, b: head[a:b].decode("latin-1").strip()
        patient, nbytes = txt(8, 88), int(txt(184, 192))
        n_records, duration, ns = int(txt(236, 244)), float(txt(244, 252)), int(txt(252, 256))
        h = {name: [f.read(width).decode("latin-1").strip() for _ in range(ns)] for name, width in _FIELDS}
        nsamp = [int(x) for x in h["nsamp"]]
        f.seek(nbytes)
        raw = np.frombuffer(f.read(), dtype="<i2")
    rec_len = sum(nsamp)
    available = raw.size // rec_len
    n_records = available if n_records < 0 else min(n_records, available)
    raw = raw[: n_records * rec_len].reshape(n_records, rec_len)

    signals, fs, annotations, start = {}, {}, [], 0
    for i, label in enumerate(h["label"]):
        block = raw[:, start:start + nsamp[i]]
        start += nsamp[i]
        if label == "EDF Annotations":
            annotations += _parse_tals(block.tobytes())
            continue
        if channels is not None and label not in channels:
            continue
        pmin, pmax, dmin, dmax = (float(h[k][i]) for k in ("pmin", "pmax", "dmin", "dmax"))
        gain = (pmax - pmin) / (dmax - dmin)
        signals[label] = ((block.ravel().astype(np.float32) - dmin) * gain + pmin).astype(np.float32)
        fs[label] = nsamp[i] / duration
    return {"patient": patient, "signals": signals, "fs": fs, "annotations": annotations}


def _parse_tals(blob):
    """EDF+ annotation lists: +onset[\\x15duration]\\x14text\\x14\\x00"""
    out = []
    for tal in blob.split(b"\x00"):
        m = re.match(rb"([+-]\d+(?:\.\d*)?)(?:\x15(\d+(?:\.\d*)?))?\x14(.*)", tal, re.S)
        if not m:
            continue
        onset, dur = float(m.group(1)), float(m.group(2) or 0)
        for text in m.group(3).split(b"\x14"):
            if text:
                out.append((onset, dur, text.decode("latin-1")))
    return out


def write_edf(path, signals, fs, patient="X X X X", annotations=None, record_s=1.0):
    """Write EDF(+). Used to make synthetic test files. signals: {label: 1-D array}."""
    labels = list(signals)
    nsamp = [int(round(fs[l] * record_s)) for l in labels]
    if labels:
        n_records = len(signals[labels[0]]) // nsamp[0]
    else:
        n_records = 1
    blocks, pmins, pmaxs = [], [], []
    for l, n in zip(labels, nsamp):
        x = np.asarray(signals[l], float)[: n * n_records]
        lim = float(np.ceil(np.abs(x).max())) + 1
        blocks.append(np.round(x / lim * 32767).astype("<i2").reshape(n_records, n))
        pmins.append(-lim)
        pmaxs.append(lim)
    if annotations is not None:
        chunks = [b"+0\x14\x14\x00"]
        for onset, dur, text in annotations:
            chunks.append(f"+{onset:g}\x15{dur:g}\x14{text}\x14\x00".encode("latin-1"))
        blob = b"".join(chunks)
        per_record = (len(blob) + 2 * n_records) // (2 * n_records) + 1
        blob = blob.ljust(per_record * 2 * n_records, b"\x00")
        blocks.append(np.frombuffer(blob, "<i2").reshape(n_records, per_record))
        labels.append("EDF Annotations")
        nsamp.append(per_record)
        pmins.append(-1.0)
        pmaxs.append(1.0)
    ns = len(labels)
    pad = lambda v, w: str(v)[:w].ljust(w).encode("latin-1")
    head = (pad("0", 8) + pad(patient, 80) + pad("synthetic", 80) + pad("01.01.00", 8) + pad("00.00.00", 8)
            + pad(256 * (ns + 1), 8) + pad("EDF+C", 44) + pad(n_records, 8) + pad(f"{record_s:g}", 8) + pad(ns, 4))
    cols = {"label": labels, "transducer": [""] * ns, "unit": ["uV"] * ns,
            "pmin": [f"{v:g}" for v in pmins], "pmax": [f"{v:g}" for v in pmaxs],
            "dmin": [-32767] * ns, "dmax": [32767] * ns, "prefilter": [""] * ns,
            "nsamp": nsamp, "reserved": [""] * ns}
    for name, width in _FIELDS:
        head += b"".join(pad(v, width) for v in cols[name])
    with open(path, "wb") as f:
        f.write(head)
        f.write(np.concatenate(blocks, axis=1).astype("<i2").tobytes())
