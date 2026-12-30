"""Project 4: where in the adult brain are receptors for gut microbial metabolites expressed?"""
import argparse
import sys
import zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from neurolib.common import banner, download

# gene: (microbial metabolite class, how firm the link is)
GENES = {
    "FFAR2": ("short-chain fatty acids", "established"),
    "FFAR3": ("short-chain fatty acids", "established"),
    "HCAR2": ("butyrate", "established"),
    "GPBAR1": ("secondary bile acids", "established"),
    "NR1H4": ("bile acids", "established"),
    "VDR": ("lithocholic acid", "established, not its main ligand"),
    "NR1I2": ("bile acids / indole derivatives", "established"),
    "AHR": ("tryptophan / indole metabolites", "established"),
    "TAAR1": ("trace amines", "established; microbial share unclear"),
    "GPR35": ("kynurenic acid", "proposed"),
    "HCAR3": ("aromatic D-amino acids", "proposed"),
    "EIF2AK3": ("TMAO (PERK)", "proposed"),
}
DONOR_FILES = {"9861": 178238387, "10021": 178238373, "12876": 178238359,
               "14380": 178238316, "15496": 178238266, "15697": 178236545}
# first match while walking from the sample's structure up towards the root
REGIONS = [("hippocampal formation", "hippocampus"), ("amygdala", "amygdala"), ("hypothalamus", "hypothalamus"),
           ("thalamus", "thalamus"), ("striatum", "striatum"), ("globus pallidus", "pallidum"),
           ("basal forebrain", "basal forebrain"), ("cingulate", "cingulate cortex"), ("insula", "insula"),
           ("frontal lobe", "frontal cortex"), ("parietal lobe", "parietal cortex"),
           ("temporal lobe", "temporal cortex"), ("occipital lobe", "occipital cortex"),
           ("cerebellum", "cerebellum"), ("mesencephalon", "midbrain"), ("myelencephalon", "medulla"),
           ("pons", "pons"), ("white matter", "white matter")]


def fetch_donor(donor, data_dir):
    folder = Path(data_dir) / "ahba" / f"normalized_microarray_donor{donor}"
    if (folder / "MicroarrayExpression.csv").exists():
        return folder
    url = f"https://human.brain-map.org/api/v2/well_known_file_download/{DONOR_FILES[donor]}"
    try:
        z = download([url], folder.parent / f"donor{donor}.zip")
        with zipfile.ZipFile(z) as zf:
            folder.mkdir(parents=True, exist_ok=True)
            for member in zf.namelist():
                name = Path(member).name            # flatten; never trust archive paths
                if name.endswith(".csv"):
                    (folder / name).write_bytes(zf.read(member))
    except (RuntimeError, zipfile.BadZipFile) as e:
        raise SystemExit(f"Could not download donor {donor}: {e}\nThe Allen server is sometimes unreliable. "
                         "Download the six 'normalized microarray' zips by hand from "
                         "https://human.brain-map.org/static/download and unzip each into "
                         f"{folder.parent}/normalized_microarray_donor<ID>/")
    return folder


def region_of(path, names):
    for sid in reversed([int(x) for x in str(path).strip("/").split("/") if x]):
        name = names.get(sid, "").lower()
        for key, region in REGIONS:
            if key in name:
                return region
    return "other"


def read_matrix(path, probe_ids):
    """Expression/PACall files have no header: probe_id, then one column per sample."""
    keep = [chunk[chunk[0].isin(probe_ids)] for chunk in pd.read_csv(path, header=None, chunksize=5000)]
    return pd.concat(keep).set_index(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--donors", nargs="+", default=list(DONOR_FILES))
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    donors = {}
    for d in args.donors:
        folder = fetch_donor(d, args.data_dir)
        probes = pd.read_csv(folder / "Probes.csv")
        probes = probes[probes.gene_symbol.isin(GENES)]
        expr = read_matrix(folder / "MicroarrayExpression.csv", set(probes.probe_id))
        pa = read_matrix(folder / "PACall.csv", set(probes.probe_id))
        samples = pd.read_csv(folder / "SampleAnnot.csv")
        onto = pd.read_csv(folder / "Ontology.csv")
        names = dict(zip(onto.id, onto["name"]))
        paths = dict(zip(onto.id, onto.structure_id_path))
        regions = np.array([region_of(paths.get(s, ""), names) for s in samples.structure_id])
        donors[d] = (probes, expr, pa, regions)
        print(f"donor {d}: {expr.shape[1]} samples", flush=True)

    # one probe per gene, the same in every donor: the one detected in the most samples
    detection = pd.concat([pa.mean(axis=1) for _, _, pa, _ in donors.values()], axis=1).mean(axis=1)
    all_probes = pd.concat([p for p, *_ in donors.values()]).drop_duplicates("probe_id")
    all_probes = all_probes.assign(det=all_probes.probe_id.map(detection))
    chosen = all_probes.sort_values("det", ascending=False).drop_duplicates("gene_symbol")
    chosen = dict(zip(chosen.gene_symbol, chosen.probe_id))

    rows = []
    for d, (_, expr, pa, regions) in donors.items():
        for gene, pid in chosen.items():
            v = expr.loc[pid].to_numpy(float)
            z = (v - v.mean()) / v.std()             # relative pattern within this brain
            calls = pa.loc[pid].to_numpy(float)
            for region in np.unique(regions):
                m = regions == region
                rows.append({"donor": d, "gene": gene, "region": region, "z": z[m].mean(),
                             "detected": calls[m].mean(), "n_samples": int(m.sum())})
    per_donor = pd.DataFrame(rows)
    per_donor.to_csv(out / "per_donor.csv", index=False)
    g = per_donor.groupby(["gene", "region"])
    table = g.agg(z=("z", "mean"), detected=("detected", "mean"), donors=("donor", "nunique"),
                  donors_above_own_mean=("z", lambda s: int((s > 0).sum()))).reset_index()
    table.to_csv(out / "gene_by_region.csv", index=False)

    order = [x for x in GENES if x in chosen]
    lines = ["# Gut-brain receptor map", "", banner(args.data_dir) +
             f"{len(donors)} adult donors. 'Detected' is the share of samples where the probe was called "
             "present above background. z shows where expression is high relative to the same gene elsewhere; "
             "it does not show that expression is high in absolute terms.", "",
             "| Gene | Metabolite link | Evidence for link | Detected (all samples) | Highest relative regions |",
             "|---|---|---|---|---|"]
    for gene in order:
        t = table[(table.gene == gene) & (table.donors >= min(2, len(donors))) & (table.region != "other")]
        top = ", ".join(f"{r.region} ({r.donors_above_own_mean}/{r.donors} donors)"
                        for r in t.nlargest(3, "z").itertuples())
        det = float(detection.loc[chosen[gene]])
        flag = f"{det:.0%}" + (" - near background, do not trust the pattern" if det < 0.2 else "")
        lines.append(f"| {gene} | {GENES[gene][0]} | {GENES[gene][1]} | {flag} | {top} |")
    missing = [x for x in GENES if x not in chosen]
    if missing:
        lines += ["", "No probe found for: " + ", ".join(missing)]
    lines += ["", "Limits: bulk tissue mRNA, not protein or cell type; few donors; a receptor being expressed "
              "does not show that the metabolite reaches it."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, col, title, cmap, lim in ((axes[0], "z", "relative expression (z)", "RdBu_r", (-1.5, 1.5)),
                                      (axes[1], "detected", "share of samples detected", "viridis", (0, 1))):
        m = table.pivot(index="region", columns="gene", values=col).reindex(columns=order)
        im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=lim[0], vmax=lim[1])
        ax.set_xticks(range(len(order)), order, rotation=60, ha="right")
        ax.set_yticks(range(len(m.index)), m.index); ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle(banner(args.data_dir) or "Receptors for gut microbial metabolites (Allen Human Brain Atlas)")
    fig.tight_layout(); fig.savefig(out / "heatmap.png", dpi=150); plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
