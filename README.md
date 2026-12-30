# README
Exploring neuroscience and neurotechnology through coding, research, and hands-on projects. Documenting my learning journey in brain science, neural systems, Python, and computational neuroscience.

| # | Project | Question | Run |
|---|---|---|---|
| 1 | `01_bci_honesty_audit` | How much does motor-imagery accuracy drop on unseen people? | `python 01_bci_honesty_audit/run.py` |
| 2 | `02_artifact_or_brain` | Is the decoder reading eye movements and muscle noise? | `python 02_artifact_or_brain/run.py` |
| 3 | `03_sleep_brain_age` | Can sleep EEG predict age, and which features matter? | `python 03_sleep_brain_age/run.py` |
| 4 | `04_gut_brain_gene_map` | Where are receptors for gut microbial metabolites expressed? | `python 04_gut_brain_gene_map/run.py` |
| 5 | `05_virtual_basal_ganglia` | What do dopamine loss and STN stimulation do in a simple model? | open `index.html` |
| 6 | `06_forgetting_curve_lab` | Which curve best describes my own forgetting? | open `index.html` |

## Status

**No real-data results yet for projects 1-4.** The code passes end-to-end tests on small synthetic datasets
that imitate the real file layouts. It has not yet been run against the real downloads.
Projects 5 and 6 work now. Project 6 needs your own recall data collected over a week.

## Run

    pip install -r requirements.txt
    python tests/test_pipelines.py      # fake data, checks the code
    node tests/test_apps.js             # optional, checks the app models (needs Node and Python)
    python run_all.py --quick           # small real-data run
    python run_all.py                   # everything: several GB, hours

Or use `run_in_colab.ipynb` in Google Colab. Results appear in each project's `results/` folder
(`summary.md`, CSV files and a figure).

## Method notes

- **1.** Left vs right fist imagery, 8-30 Hz, CSP+LDA and tangent space+logistic regression. Compares random-trial,
  unseen-people and within-person splits. Subjects 88, 92 and 100 are excluded (inconsistent recordings).
- **2.** Broadband 1-75 Hz. FastICA per person, with simple rules to flag eye and muscle components. Retrains on
  raw and cleaned data, and on the removed signal. The rules are heuristics: inspect `components_removed.csv`.
- **3.** Sleep-cassette recordings, age read from the EDF header. Both nights of a person stay in one fold.
- **4.** One probe per gene, chosen by detection rate. The links between some receptors and microbial
  metabolites are only proposed; the output table says which.
- **5.** A teaching model with hand-chosen weights. Not fitted to data and not for medical use.
- **6.** Each pair is tested once. Models compared by AICc. With few tests they are often indistinguishable.

## Data and citations

- EEG Motor Movement/Imagery Dataset v1.0.0: Schalk et al., IEEE TBME 2004; https://doi.org/10.13026/C28G6P
- Sleep-EDF Database Expanded v1.0.0: Kemp et al., IEEE TBME 2000; https://physionet.org/content/sleep-edfx/1.0.0/
- Allen Human Brain Atlas: Hawrylycz et al., Nature 2012; https://human.brain-map.org (check its terms of use)
- PhysioNet: see the citation requested on each dataset page.

Raw data is not included in this repository.
