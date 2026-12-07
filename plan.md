# TCR–pMHC Docking Benchmark — Project Plan

> Benchmark a representative set of docking / co-folding algorithms on their
> ability to **reconstruct** TCR–pMHC complex structures **and** to
> **discriminate** real (cognate) complexes from non-real (decoy) pairings,
> then dissect *where and why* each method fails.

## Thesis (committed scope)

**The field lacks a clean, recent, leakage-controlled TCR–pMHC docking benchmark.**
Existing comparisons are small, reuse the same crystal structures the deep-learning
methods were trained on, and rarely dissect *why* a method gets the geometry wrong.
This project builds that benchmark on **TCRVDB2** (VDJdb v2 as the recent,
specificity-level pairing + temporal-metadata source; see the dataset note below)
and answers one question:

> **Which docking method actually places the TCR on the pMHC correctly — and where
> do they fail (crossing angle, CDR3 placement, germline bias)?**

Concretely:

- **Methods — three paradigms side by side:**
  - *rigid-body:* **ZDOCK**, **ClusPro**
  - *flexible / information-driven:* **HADDOCK**
  - *deep-learning:* **AF3**, **tFold(-TCR)**, **DFMDock**, **DiffDock-PP**, **GeoDock**
- **Score:** **DockQ / CAPRI class** (+ its Fnat/iRMSD/LRMSD components, §5.1).
- **Dissect failures** with **kinapse docking-geometry features** (§5.2): crossing /
  incident angle, CDR3α/β placement & apex, and **germline bias** (does the method
  dock via the conserved V-gene framework rather than reading the CDR3/peptide?).
- **The central risk — training-set leakage.** AF3 and tFold were trained on these
  very PDBs, so a naive DockQ is inflated. Control for it three ways (all wired into
  the splits, [docs/datasets.md](docs/datasets.md) §2):
  1. **apo / unbound structures** — dock the separately-solved unbound TCR and pMHC,
     not the bound crystal conformers;
  2. **temporal split** — evaluate on complexes deposited **after** each model's
     training cut-off (AF3 ~2021-09; tFold/others later), reported per-model;
  3. **hard / mutant cases** — the ATLAS affinity-mutant complexes and low-homology
     TCRs, where memorisation cannot carry the prediction.

> **Dataset note — "TCRVDB2".** VDJdb v2 is sequence-only, so it supplies the
> *recent, leakage-relevant pairing list and temporal metadata*; the **native
> structures DockQ needs come from the solved-crystal subset** (ATLAS-TCR + TCR3d +
> PDB) cross-referenced to those pairs. If instead a specific structural "TCRVDB2"
> release is meant, point me at it and the dataset layer swaps in — the harness is
> source-agnostic.


**Tooling backbone:** `kinapse` (TCR annotation, IMGT numbering,
docking geometry, `ifscore` scoring incl. DockQ, structural agreement) + a thin,
modular evaluation layer (`dockbench`) added here.

---

## 1. Aim & scientific questions

Predicting the TCR-pMHC complex is hard, as the interface is shallow and low-affinity, the peptide is small and buried, the TCR CDR3 loops are
hypervariable with no templates, and the binding geometry, although largely conserved,
varies across different TCR-pMHC complexes.

This project asks three questions, in order of importance:

1. **Reconstruction.** Given a known-binding TCR and pMHC, how accurately does
   each method rebuild the native complex? (DockQ, interface RMSD, docking
   geometry, peptide placement, retained interface contacts, CDR loop conformations)
2. **Discrimination.** Does each method *work better on real complexes than on
   non-real ones*? i.e. can a method's own confidence / interface-quality signal
   separate cognate pairs from decoys?
   This is a secondary question that ties in with binding prediction, however for this data-leakage will be a major issue and has to be kept in mind!
3. **Shortcomings.** Where does docking break — flipped/reversed geometry,
   wrong peptide register, Class II vs Class I, affinity-matured vs germline-like
   TCRs, MHC-allele generalisation, over-confident decoys, TCR placement on pMHC, interal TCR geometry, CDR loop length, ....
   There are many ways docking can fail, and this list is not exhaustive. This can be expanded as part of the project.

---

## 2. Datasets
Sequence only: VDJDB2:
only to be used with cofolding models, as no sturctures are associated.
Negative dataset created (csv files of sequences)
as this is a huge dataset vdjdb dataloader in smaller subsets. Each subset can then be processed independently to manage memory and computational load.

### 2.1 Positives — ATLAS

**ATLAS** (Borrman et al. 2017, "Altered TCR Ligand
Affinity and Structure") is a curated set of crystallographic TCR–pMHC complexes
(wild-type and affinity-engineered point mutants) with associated binding data. We
use it as the **positive** set: each real complex serves simultaneously
as (a) the ground-truth structure for reconstruction metrics and (b) a *positive
label* for discrimination.
The affinity annotations let us later
test whether docking quality or confidence tracks measured affinity (this can be left for future work).

On disk:
- **Metadata:** `ATLAS.tsv` — 697 rows × 33 cols,
  Columns include `TCRname`, `MHCname` (allele, e.g.
  `HLA-A*02:01`, `H-2Kb`; 24 unique), `PEPseq` (129 unique), `TCR_mut`/`MHC_mut`/
  `PEP_mut`, `Kd_microM`, `Kon`/`Koff`, `DeltaG_kcal_per_mol`,
  `Delta_DeltaG_kcal_per_mol` (ΔΔG; populated in 591/697 rows), `true_PDB`,
  `template_PDB`, `Resolution`, `CDR`, `wtCDRseq`, `TCR_PDB_chain`. 53 unique TCRs.
- **Structures:** `ATLAS/structures/true_pdb/<PDBID>.pdb` —
  ~121 files, the real experimental **bound** complexes (chains e.g. `A C D E` =
  MHC-heavy / peptide / TCRα / TCRβ; β2m stripped). ~**87 unique crystal PDBs**
  expanded to 697 affinity rows by WT + many point mutants. Also present:
  `mutated_pdb/`, Rosetta `designed_pdb/` (520) / `backrub_pdb/` (502), and
  TFold/OpenMM-minimised variants (downstream, not raw ATLAS).
- **Structure-backed subset:** `/mnt/larry/lilian/DATA/ATLAS/atlas_real_structures.tsv`
  — the 115 rows (87 unique `true_PDB`) that actually have a crystal on disk. This
  is the clean positive set for a docking benchmark.

ATLAS.tsv carries TCR identity by *name* only; full α/β chain sequences are derived
from the PDB. I have previously processed this dataset to get the full α/β chain sequences for all TCRs-pMHC complexes. The full sequence files are located here:
xxxxx this is important for co-folding models where the sequence for TCR and pMHC is needed as input.

**Clean-up before benchmarking** (standard for a crystal benchmark):
- keep protein + peptide; strip waters, ions, non-biological het atoms, alt-locs;
- split into canonical chains (TCRα=A, TCRβ=B, MHC=M, β2m=N, peptide=P) via
  kinapse's loader so all downstream chain references are uniform;
- optional light energy-minimisation (OpenMM) to remove clashes for fair scoring;
- de-duplicate near-identical complexes; record redundancy for leakage-aware splits.

- this was already done for the real crystaal structures in ATLAS and is located in the folder

### 2.2 Negatives — shuffled ATLAS

Negatives are **non-cognate TCR-pMHC pairings** built by shuffling ATLAS: take a
TCR from one complex and a pMHC from another so that the pair is (almost certainly)
non-binding. These have **no native complex structure** and therefore
a good method should fail to confidently dock a decoy. Negatives therefore feed
the discrimination metric, not the reconstruction metrics,
which require a native reference.

**A ready-made ATLAS decoy file was already made**
`ATLAS/atlas_nonbinder_pairs.csv` — 229 rows pairing a real
TCR (`TCRname`, `TCR_true_PDB`, with `seq_tcr_alpha`/`seq_tcr_beta`) against a decoy
peptide/pMHC (`Decoy_MHCname`, `Decoy_true_PDB`, `Decoy_PEPseq`, `seq_peptide`,
`seq_mhc_heavy`/`seq_mhc_light`) **matched on `MHC_type` and peptide length
(`pep_len`)**

The generator is `dockbench/make_atlas_negatives.py` (run:
`python -m dockbench.make_atlas_negatives --out data/atlas_negatives.csv`), which
emits all three tiers below with binder filtering.


Three decoy difficulties (all supported):

| Tier | Construction | Why |
|---|---|---|
| **Easy** | TCR paired with a pMHC of a **different MHC allele / different peptide**, drawn at random (use seed for replicability) | baseline separability |
| **Hard (same-allele)** | TCR paired with a **different peptide on the same MHC allele** | forces the method to read the *peptide*, not just the MHC frame |
| **Very hard (swap-partner)** | swap cognate partners *within the same allele group*, matched on peptide length | removes trivial length/allele cues |

**notes on negative datasets:**
- A shuffled pair must not accidentally be a known binder — candidates are filtered
  against the **full ATLAS** known-cognate `(TCR, peptide)` set by
  `dockbench/make_atlas_negatives.py` (verified: 0 known-binder leaks among the
  generated negatives), with an optional `--extra-binders` CSV hook for
  VDJdb/IEDB/McPAS lists.
- Fix the **positive:negative ratio** per analysis (1:1 for clean AUROC; also
  report a realistic 1:10+ enrichment setting).
- For methods that need input subunits (docking, not co-folding), negatives are
  the **unbound/separated** TCR and pMHC coordinates; for co-folding methods they
  are just the **sequences** . The dataset builder emits both
  representations (sequence + separated-structure) per pair, mirroring the
  `split_components/` + `randomized_pairs/` layout already used in
  `DFMDock_eval_randomized_matched/`.

### 2.3 Splits & leakage control

TCR–pMHC generalisation is dominated by information leakage. Report every metric
under multiple split regimes:
- **Random** (upper bound / sanity),
- **Leave-one-epitope-out (LOEO)** and **leave-one-allele-out**,
- **Leave-one-TCR-cluster-out** (cluster CDR3β by sequence identity),
- for co-folding models, additionally a **template/time cut-off** split (PDBs
  after the model's training cut-off) to catch memorisation.

### 2.4 Dataset contract (what the evaluator consumes)

The benchmark is **manifest-driven**. `dockbench/build_dataset.py` produces one CSV
whose schema is a superset of the user's existing
`binding_manifest_complex_sources.csv` (TCR3d) so prior tooling interoperates:

```
sample_id, model, label, source, split,
ground_truth_path, modelled_path,                 # native (positives) + predicted
tcr_path, pmhc_path,                              # separated subunits (docking methods)
tcr_alpha_seq, tcr_beta_seq,                      # co-folding input: TCR α/β
mhc_seq, mhc_light_seq, peptide_seq,              # co-folding input: MHC heavy(α) / β2m(β) / peptide
mhc_class, mhc_allele, epitope, tcr_name, decoy_tier
```

`mhc_light_seq` is β2-microglobulin (class I) or the MHC-β chain (class II) — the
"light"/N chain a co-folding model needs. The loaders live in
`dockbench/datasets.py`: `load_atlas_positives()` (reads `atlas_real_structures.tsv`,
maps `structures/true_pdb/<PDB>.pdb`, extracts co-folding sequences from the crystal
with kinapse under `--with-sequences`) and `load_atlas_negatives()` (reads
`atlas_nonbinder_pairs.csv` or a `--neg-csv` from `dockbench/make_atlas_negatives.py`;
sequences come straight from the file).

Model runs add a `modelled_path` (and any native confidence columns such as
`iptm`, `ptm`, `plddt`, `ranking_score`) per (sample × model). The evaluator's
input is thus the triple the user specified: **ground truth, modelled, label**.

---

## 3. Models to evaluate
Not all of these have to be run. they are ordered in roughly decreasing importance for benchmarking purposes.
### 3.1 Co-folding / end-to-end (sequence → complex)
These take sequences and emit a complex + a self-confidence score.

| Model | Notes | On disk |
|---|---|---|
| **AlphaFold3** | current accuracy leader for TCR–pMHC (median DockQ ~0.6–0.7); outputs pLDDT/pTM/ipTM/PAE | `alphafold` env; |
| **AlphaFold-Multimer (AF2.3)** | the cheap baseline; via ColabFold or local | `alphafold`, `alphaflow` outputs |
| **TCRdock** (Bradley) | AF2 pipeline specialised for TCR:pMHC docking geometry; emits a docking-geometry Z-score | |
| **RoseTTAFold2 / RFAA** | all-atom folding baseline
| **TCRmodel2** (Pierce lab) | AF-Multimer with TCR-specific MSAs/templates |
| **tFold-TCR** (Tencent) | MSA-free ESM-PPI + folding trunk; | |
| **Boltz-2** | open co-folding + binding-affinity head (affinity output is a strong discrimination signal)  |
| **Boltz-1** | open AF3-class co-folding  |
| **Chai-1** | open co-folding, competitive with AF3 |
| **Protenix** (ByteDance) | open AF3 reproduction |
| **OpenFold-Multimer** | reproducible AF2 baseline | `openfold_env` |
| **ESMFold** | language-model folder; weak on complexes — sanity/floor baseline | available |

### 3.2 TCR-specialised structure builders (components, for the docking track)
| Model | Role |
|---|---|
| **ImmuneBuilder / TCRBuilder2** | fast TCR V-domain models to feed classical/AI dockers |
| **LightMHC** | fast MHC/pMHC modelling |

### 3.3 Classical / physics-based docking (subunits → complex)
Given separated TCR and pMHC, search + score poses.

| Model | Type | On disk |
|---|---|---|
| **HADDOCK3** | information-driven (restraints from CDR/MHC groove); strongest *classic* TCR–pMHC docker |
| **RosettaDock / TCRFlexDock** | flexible-backbone refinement docking |
| **ClusPro / PIPER** | FFT rigid-body (server) |
| **ZDOCK (+ ZRANK/IRAD rescore)** | FFT rigid-body |
| **MEGADOCK 4** | GPU FFT rigid-body, high-throughput |
| **pyDock** | rigid-body + electrostatics/desolvation rescoring |
| **LightDock** | swarm optimisation, flexible via ANM |
| **ATTRACT** | coarse-grained docking (appears in the DiffDock-PP baseline set)

### 3.4 AI-based docking (subunits → complex, learned, no co-folding)
| Model | Type | On disk |
|---|---|---|
| **DiffDock-PP** | diffusion generative rigid docking |
| **DFMDock** | diffusion / flow docking with energy head; user has a TCR-tuned fork + randomized-decoy eval |
| **EquiDock** | SE(3)-equivariant one-shot rigid docking (fast, lower accuracy)
| **GeoDock** | listwise/attention flexible docking
| **AlphaRED** | AF-initialised + replica-exchange refinement (large/flexible) | optional |

### 3.5 Reference-free QA & affinity heads (feed discrimination)
Even methods that only score a given pose matter, because discrimination can run
on a scoring signal rather than full re-docking.

| Tool | Signal | In kinapse |
|---|---|---|
| **DockQ** | reference-based pose quality | `scoring:dockq` (stable) |
| **pDockQ / pDockQ2** | confidence→quality from pLDDT+PAE | derivable from co-fold outputs |
| **PRODIGY** | predicted binding affinity from contacts | `scoring:prodigy` |
| **DProQA** | reference-free predicted DockQ (graph transformer) | `scoring:dproqa` |
| **DeepRank-GNN-esm** | predicted fnat | `scoring:deeprank` |
| **FoldX / Rosetta ΔG** | physics interface energy | `ifscore` (licensed) |
| **Boltz-2 affinity** | learned affinity | from Boltz-2 run |

**Committed benchmark set**:

| paradigm | methods | input | leakage-free? |
|---|---|---|---|
| **rigid-body** | **ZDOCK**, **ClusPro** | separated TCR + pMHC subunits | yes (no learned complex prior) |
| **flexible / info-driven** | **HADDOCK** | subunits + CDR/groove restraints (from kinapse) | yes |
| **deep-learning** | **AF3**, **tFold-TCR**, **DFMDock**, **DiffDock-PP**, **GeoDock** | AF3/tFold: sequences; DFMDock/DiffDock-PP/GeoDock: subunits | **no — leakage-controlled via apo + temporal + mutant splits** |

---

### 4.1 Pipeline
```
build_dataset.py ──► manifest.csv  (ground_truth, modelled*, label, inputs)
                           │
      (model runners, out of scope for the eval script; optional kinapse runners)
                           │  adds modelled_path + native confidence cols
                           ▼
       python -m dockbench.evaluate run  manifest.csv
                           │
   ┌───────────────────────┼───────────────────────────────┐
   ▼                       ▼                                 ▼
annotate (kinapse)   per-complex metrics (registry)   collect → per_complex.csv
   chains A/B/M/N/P   DockQ · geometry · interface ·
   IMGT, CDRs         RMSD · confidence
                           │
                           ▼
            dataset-level metrics (registry): discrimination,
            success rates, per-target/allele breakdowns
                           ▼
        results/: per_complex.csv, discrimination.csv, success.csv
        (figures via notebooks/dockbench_analysis.ipynb)
```

Adding a metric = drop a `@complex_metric` / `@dataset_metric` class in
`dockbench/metrics.py`. The runner discovers it, honours `needs_native` (so
native-requiring metrics auto-skip negatives), records per-metric status/runtime,
and never fails the whole run on one metric's exception. Metric *sets*
(`fast`, `default`, `all`) are the `METRIC_SETS` dict in `dockbench/metrics.py`.

### 4.3 kinapse integration (exact entry points)
Reuse (do **not** reimplement). Confirmed import paths in the `kinapse` env:

```python
from kinapse.structures import TCR, TCRpMHC, analyze_interface   # annotation + interface
from kinapse.scoring   import infer_tcr_pmhc_chains, score_tcr_pmhc  # chain split + DockQ/PRODIGY/...
from kinapse.geometry  import calc_tcr_pmhc_geometry             # docking angles
from kinapse.benchmarks import structural_agreement, assign_tier  # per-CDR/iRMSD + tiers
from kinapse.regions   import CDR_FR_RANGES, VARIABLE_RANGE       # IMGT CDR/FR ranges
```

- **Annotation / chain ID / IMGT numbering.** `TCRpMHC(input_pdb=…)` loads a
  validated TCR half + pMHC scaffold; `TCR(...)` runs ANARCI/ANARCII IMGT numbering
  and α/β pairing by interface contacts. **Caveat:** kinapse's native pMHC
  classifier is only a length heuristic and does **not** reliably identify β2m or
  MHC class. For trustworthy TCR-vs-pMHC chain split use
  `infer_tcr_pmhc_chains(pdb) -> (rec, lig)` (rec = TCR α/β; lig = everything else);
  for full TCR-aware pMHC annotation use the external **STCRpy** loader
  (`kinapse.structure_analysis.stcrpy`, needs `KINAPSE_STCRPY_PYTHON`).
- **DockQ / PRODIGY / interface-geometry / DProQA / DeepRank** — via
  `score_tcr_pmhc(model, native=…, scorers="fast"|"default"|"all")`, returns
  `{'<scorer>__<metric>': value}` (e.g. `dockq__dockq/__irmsd/__lrmsd/__fnat`).
  **DockQ is not vendored** — it runs in the external `ifscore` package, each
  scorer in its own uv env (so DockQ's `numpy<2` never clashes with PRODIGY's
  `numpy>=2`). Setup once: `pip install ifscore && ifscore install all`.
- **Per-CDR / iRMSD / framework RMSD + HQ/MQ/AQ/LQ tiers** —
  `structural_agreement(model_pdb, gt_pdb)` → `struct__*_rmsd`, `struct__cdr_irmsd`;
  `assign_tier(irmsd, dockq)`.
- **Docking geometry.** `TCRpMHC(...).docking_geometry()` or
  `calc_tcr_pmhc_geometry(...)` → a flat dict: `incident_angle` (TCR-plane vs
  MHC-plane — the crossing/incident term), canonical-frame docking angles
  (`theta_rA/phi_rA/...`), CDR3 bend/apex, `tilt_*`, side-sign flags. **No explicit
  "crossing angle" or contact-footprint output** — footprints are built here from
  the interface residues (`analyze_interface`), and the reversed/off-register flip
  call uses the crystal-calibrated contact-footprint method (memory
  `immrep2026-af3-flip-detection`).
- **RMSD / TM-score** — `kinapse.dynamics_analysis.run_rmsd_tm` (TMalign wrapper
  needs a `TMalign` binary on PATH).
- **Existing harness to study/extend** — `kinapse.benchmarks.scorer_benchmark.run_scorer_benchmark(gt_dir, model_dir, neg_dir, ...)`
  already returns `{"scores","agreement","discrimination","tiers"}`. `dockbench`
  is a cleaner, manifest-driven, multi-model re-frame of the same idea; we borrow
  its discrimination/tier logic rather than re-derive it.

**Format caveat:** kinapse parses **PDB** via Biopython; there is **no mmCIF
reader**. Model outputs in `.cif` (AF3, Boltz, Chai all emit CIF) must be converted
to `.pdb` first — `dockbench.evaluate.to_pdb` does this on ingest.

Add here (the project's own code):
- the **manifest/dataset builder** with the three decoy tiers + binder filtering;
- the **two-level metric registry** and runner with resume;
- the **discrimination analysis** and the **shortcoming-analysis** reports/plots;
- peptide-RMSD and interface residue P/R/F1 metrics (thin, on top of
  `analyze_interface`).

### 4.4 Environments
- **Driver / evaluation:** the `kinapse` env
  (`/home/lilian/.local/share/mamba/envs/kinapse`, editable `import kinapse`;
  python 3.10, ships anarci/anarcii/biotite/biopython/mdtraj/freesasa/sklearn).
  Activate with `mamba activate kinapse`. `ifscore` scorers self-provision
  isolated uv envs (`ifscore install all`). (The old `prody` env is legacy and not
  used by current kinapse.)
---

## 5. Evaluation metrics

Grouped. Per-complex metrics apply to positives (need a native);
confidence also applies to negatives; discrimination is dataset-level.
CAPRI/DockQ thresholds are the field standard.

### 5.1 Complex reconstruction vs native
- **DockQ** (0–1) and its **CAPRI class** (Incorrect <0.23 / Acceptable ≥0.23 /
  Medium ≥0.49 / High ≥0.80). Primary headline metric.
- **DockQ components:** **Fnat** (native contacts recovered), **Fnonnat**,
  **iRMSD** (interface backbone RMSD), **LRMSD** (ligand RMSD after receptor
  superposition).
- **Cα iRMSD over the 6 CDR loops** and **framework RMSD** (kinapse
  `structural_agreement`), plus the **HQ/MQ/AQ/LQ tier**.
- **Peptide RMSD** — peptide placement after MHC superposition. *The* TCR–pMHC
  failure mode; reported separately because a complex can look fine while the
  peptide register is wrong.
- **Per-CDR backbone RMSD** (CDR3α, CDR3β especially) — where the hard,
  template-free modelling lives.
- **Complex TM-score** (global fold agreement) as a coarse companion to DockQ.
- **Contact-footprint overlap** on MHC and peptide (which MHC helices / peptide
  positions are contacted) — Jaccard of native vs predicted footprints.


### 5.2 Docking-geometry fidelity (TCR-specific)
Captures how the TCR sits, which DockQ can partly miss.
- **Crossing / incident / docking-angle error** vs native (kinapse `geometry`).
- **Tilt / pitch** of the TCR over the groove.
- **Flipped / reversed-docking detection** — categorical: canonical vs reversed vs
  off-register, using the crystal-calibrated contact-footprint method. A method can score moderate DockQ yet be flipped; flag it explicitly.

### 5.3 Interface quality
- **Fnat / Fnonnat** (also in DockQ) and **native contact-map overlap**.
- **Interface-residue recovery** — precision / recall / **F1** of predicted vs
  native interface residues, reported **separately for the TCR side and the pMHC
  (peptide vs MHC) side**.
- **Buried SASA** agreement and **# interface contacts** (kinapse geometry scorer).
- **Clash score / physical validity** of the predicted interface.

### 5.4 Model self-confidence (also computable on negatives)
These are the signals discrimination runs on; they need no native.
- **ipTM, pTM, interface-PAE, interface-pLDDT** (co-folding models).
- **pDockQ / pDockQ2** (derived from pLDDT + PAE).
- **Ranking / confidence score** (DiffDock-PP, DFMDock energy, HADDOCK score,
  Rosetta I_sc, ClusPro cluster size).
- **Reference-free predicted quality** (DProQA predicted DockQ, DeepRank fnat).
- **Predicted affinity** (Boltz-2, PRODIGY).

### 5.5 Discrimination: real vs non-real (the headline differentiation metric)
For each model and each candidate **score** `s` (for positives also
the achieved DockQ), over the positive+negative set:
- **AUROC** and **AUPRC** of `label ~ s` — the primary "does docking work better
  on real than non-real" number. Reported per decoy tier (easy / same-allele /
  swap) because separability collapses as decoys get harder.
- **Mann–Whitney U / AUC** and **Cohen's d** — effect size of the
  positive-vs-negative score gap.
- **Enrichment** at a realistic imbalance (e.g. top-k precision at 1:10).
- **Per-target discrimination** — within a fixed MHC allele / epitope, can the
  method rank the cognate TCR above same-allele decoys? (Averaged AUROC across
  targets; this is the discrimination that survives leakage control and is the
  most meaningful.)
- **Confidence calibration** — reliability curve / ECE: are high-confidence
  predictions actually correct, and (crucially) are decoys appropriately
  low-confidence? Over-confident decoys are a named failure mode.

### 5.6 Efficiency & robustness
- **Success/coverage rate** — fraction of inputs that produced a parseable complex
  (co-folding/docking sometimes crash or return garbage).
- **Acceptable-rate** — fraction with DockQ ≥ 0.23 (and Medium/High rates).
- **Runtime & hardware** per complex (CPU/GPU, wall-clock) — practicality matters
  for a benchmark.

---

## 6. Analysis of shortcomings (the "why it fails" deliverable)

Cross-tabulate every per-complex metric against complex properties to localise
failure. Planned cuts:
- **Peptide register vs global DockQ** — how often is the complex "right" but the
  peptide wrong?
- **Flipped/reversed rate per method** — and whether confidence catches it.
- **Class I vs Class II** — Class II is typically much worse; quantify the gap.
- **Germline-like vs affinity-matured TCRs** (ATLAS mutants) — does accuracy /
  confidence track measured affinity (ΔG/ΔΔG)?
- **MHC-allele / epitope generalisation** — accuracy under LOEO / leave-allele-out
  vs random split; co-folding memorisation under the time-cut-off split.
- **CDR3 length & loop flexibility** — error vs CDR3β length; which loop dominates
  the error.
- **Over-confident decoys** — the negatives a method ranks as confident binders;
  inspect what they share (same allele? similar CDR3? anchor-matched peptide?).
- **Classical vs AI vs co-folding** — do classical dockers, given *true* unbound
  subunits, ever beat co-folding on geometry? Where does each paradigm win?
- **Scoring vs sampling failure** — for classical dockers, is the native pose in
  the decoy set but mis-ranked (scoring failure), or never sampled?

Output: with the summary tables, the discrimination
AUROC-per-tier table, and diagnostic plots (DockQ distributions per model;
score-separation violin plots positives vs each decoy tier; calibration curves;
peptide-RMSD vs DockQ scatter; per-allele heatmap).
---

## 9. Risks & caveats

- **Chain-mapping correctness** is load-bearing: DockQ / interface metrics are
  garbage if TCR/pMHC/peptide chains are mis-assigned. kinapse's auto-derivation
  mitigates this, but every new model's output chain naming must be mapped
  (`chain_map`) and spot-checked.
- **No native for negatives** → discrimination must rely on confidence/QA signals,
  not DockQ. Keep the two metric levels strictly separate.
- **Co-folding leakage:** ATLAS PDBs may be in AF3/Boltz/Chai training sets;
  without the time-cut-off split, reconstruction numbers are optimistic.
- **Decoy validity:** an unfiltered "negative" might be a real binder; always
  filter against known-cognate databases and report the filter.
- **Classical dockers need good unbound subunits;** modelling error in the input
  TCR/pMHC confounds the docking comparison — control by also docking *bound-form*
  subunits as an upper bound.
- **Licences:** AF3 weights, FoldX, Rosetta, ClusPro/HADDOCK servers have
  access/usage constraints; record provenance per column.

---

## 10. Key references (methods + thresholds)

- **ATLAS** — Borrman et al., *Proteins* 2017 (TCR–pMHC affinities & structures).
- **DockQ / CAPRI classes** — Basu & Wallner 2016; Lensink et al. CAPRI.
- **TCRdock** — Bradley, *eLife* 2023 (AF2 for TCR:pMHC docking geometry).
- **TCRmodel2** — Yin et al., *NAR* 2023.
- **tFold-TCR** — Tencent AI4S (MSA-free TCR–pMHC folding).
- **AlphaFold3** — Abramson et al., *Nature* 2024; **Boltz-1/2** — Wohlwend et al.
  2024/2025; **Chai-1** — Chai Discovery 2024.
- **DiffDock-PP** — Ketata et al. 2023; **DFMDock** — diffusion docking w/ energy.
- **HADDOCK** — Dominguez et al. 2003; van Zundel et al. (HADDOCK3).
- **pDockQ / pDockQ2** — Bryant et al. 2022; Zhu et al. 2023.
```
