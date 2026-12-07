# student_docking_benchmark

A clean, leakage-controlled **TCR–pMHC docking benchmark**: which docking method
actually places the TCR on the pMHC correctly, and where do they fail (crossing
angle, CDR3 placement, germline bias)? Positives = **ATLAS-TCR** crystals;
negatives = shuffled ATLAS. Built as a thin layer on [`kinapse`](../kinapse).

- **[plan.md](plan.md)** — thesis, methods, metrics, leakage controls.
- **[docs/datasets.md](docs/datasets.md)** — datasets (ATLAS, VDJdb, IEDB, 10x/TRAIT) + splits.

## Layout

```
dockbench/
  datasets.py           ATLAS loaders (positives/negatives) + co-folding sequence extraction
  make_atlas_negatives.py  3-tier shuffled-negative generator (easy/same_allele/swap) + binder filter
  build_dataset.py      assemble positives + negatives (+ splits, + sequences) -> manifest.csv
  metrics.py            all metrics + tiny registry (add one with @complex_metric / @dataset_metric)
  evaluate.py           manifest IO + runner + CLI
examples/
  load_tcr_pmhc.py   load/annotate a TCR-pMHC with kinapse pulled REMOTELY from GitHub
notebooks/
  colab_load_and_build.ipynb   Colab: install kinapse from GitHub, load/process, build a manifest
  dockbench_analysis.ipynb     loads a run and renders all figures (Colab-ready)
```

## Remote kinapse (no local checkout)

`kinapse` is public at `github.com/LilianDenzler/kinapse` and pip-installable:

```bash
pip install "kinapse[structures,geometry] @ git+https://github.com/LilianDenzler/kinapse.git"
python examples/load_tcr_pmhc.py 1AO7        # fetch from RCSB, annotate + geometry
```

The script and `notebooks/colab_load_and_build.ipynb` install kinapse from GitHub and
force the pip-installable ANARCII backend (`tcr_kwargs={"legacy_anarci": False}`), so
they run on a clean Colab runtime with no bioconda.

## Install

```bash
mamba activate kinapse            # backbone env: `import kinapse` works here
pip install -e .                  # local checkout
# or straight from GitHub:
#   pip install "dockbench @ git+https://github.com/LilianDenzler/dockbench.git"
# one-off, for DockQ/PRODIGY (external, isolated uv envs):
pip install "ifscore @ git+https://github.com/LilianDenzler/scoring_functions" && ifscore install all
```

Metrics import `kinapse` lazily, so building datasets and `evaluate list` work
without the scoring extras.

## Workflow

```bash
# 1. manifest (87 ATLAS positives + 229 shuffled negatives); add a split scheme
python -m dockbench.build_dataset --out data/manifest.csv --split loeo

#    co-folding-ready (extract TCR α/β, MHC, peptide sequences from each crystal):
python -m dockbench.build_dataset --out data/manifest.csv --with-sequences

#    regenerate negatives in all 3 difficulty tiers (easy/same_allele/swap), then use them:
python -m dockbench.make_atlas_negatives --out data/atlas_negatives.csv --per-tcr 3
python -m dockbench.build_dataset --out data/manifest.csv --neg-csv data/atlas_negatives.csv

#    smoke test: positives modelled by their own native (DockQ ~ 1)
python -m dockbench.build_dataset --out data/selftest.csv --self-test --pos-only

# 2. (external) run each docking/co-folding method to fill `modelled_path` per (sample x model)

# 3. evaluate  (metric sets: fast / default / all)
python -m dockbench.evaluate run data/manifest.csv --metrics default --out results/
python -m dockbench.evaluate list

# 4. analyse: open notebooks/dockbench_analysis.ipynb, point RESULTS_DIR at results/
```

## Input contract

One manifest CSV, one row per `(sample, model)` — the triple **ground truth /
modelled / label**: `sample_id, model, label (1/0), ground_truth_path,
modelled_path, tcr_path, pmhc_path, mhc_allele, epitope, decoy_tier, split`, plus
optional confidence columns (`iptm, ptm, plddt, ranking_score, affinity, …`).

## Metrics

- **Per-complex** (one row each): `dockq` (+CAPRI), `structural` (per-CDR/iRMSD +
  tier), `geometry` (crossing/incident angle, CDR3 bend + error vs native),
  `interface` (BSA/contacts/P-R-F1), `confidence` (ipTM/pTM/… passthrough).
  Native-requiring metrics auto-skip negatives.
- **Dataset-level** (one row per model): `discrimination` (real-vs-decoy
  AUROC/AUPRC/Cohen's d, overall + per decoy tier + per target), `success` (CAPRI
  acceptable/medium/high rates, median DockQ).

Add a metric by writing a `@complex_metric` / `@dataset_metric` class in
`metrics.py` — the runner discovers it, namespaces its outputs, and never fails the
run on one metric's exception.

## Notebook

`notebooks/dockbench_analysis.ipynb` renders the benchmark figures automatically
(leaderboard, DockQ/CAPRI, discrimination per decoy tier, geometry-failure, etc.).
It runs out of the box: if no results CSV is present it generates a labelled
**synthetic demo** so every figure draws; point `RESULTS_DIR` at a real run to use
your data. Colourblind-safe palette, fixed per-method colours.
