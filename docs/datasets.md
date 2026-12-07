# Benchmark Datasets & Splits

Companion to [plan.md](../plan.md). Defines the **test sets** for the TCR–pMHC
docking benchmark: the primary ATLAS positives + shuffled negatives, how we
**split** them for leakage-aware evaluation, and the **complementary datasets**
(sequence-only sets for co-folding assessment; omics-scale sets with verified
non-binders) we can fold in to broaden coverage.

Two kinds of question drive what a dataset is good for:
- **Reconstruction** (DockQ, iRMSD, geometry) needs a **native 3D structure** → only
  structural datasets (ATLAS, and structural complements) qualify.
- **Discrimination** (real vs non-real) needs only a **label** (binder / non-binder)
  and a model's own confidence → sequence-only and omics datasets qualify, and are
  far larger. These are exactly the sets for **co-folding** assessment, where the
  model takes sequences in and we ask "is it more confident on real pairs?".

---

## 1. Primary benchmark data

### 1.1 Positives — ATLAS-TCR

`/mnt/larry/lilian/DATA/ATLAS` (Borrman et al. 2017). Crystallographic TCR–pMHC
complexes with binding data; the only set here that supports reconstruction metrics.

| artifact | path | content |
|---|---|---|
| affinity table | `ATLAS.tsv` | 697 rows × 33 cols; WT + mutant measurements |
| structure-backed subset | `atlas_real_structures.tsv` | 115 rows → **87 unique crystals** |
| bound complexes | `structures/true_pdb/<PDBID>.pdb` | ~121 PDBs (chains MHC/pep/TCRα/TCRβ; β2m stripped) |
| modelled mutants | `mutated_pdb/`, `designed_pdb/` (520), `backrub_pdb/` (502) | Rosetta variants — *not* used as positives |
| ready-made decoys | `atlas_nonbinder_pairs.csv` | 229 shuffled non-binders (see §1.2) |

**Composition of the 87 positive crystals** (computed from `atlas_real_structures.tsv`):

- **MHC class:** ~75 class I, ~12 class II (human HLA-DQ/DR + mouse I-A/I-E).
- **Organism:** mostly human, ~11–12 mouse (H-2Kb, H-2Ld, I-Ab, I-Ek).
- **Alleles:** 21 unique, **heavily dominated by HLA-A\*02:01 (34/87 ≈ 39 %)**; then
  HLA-B\*35:08 (6), H-2Ld (6), H-2Kb (5), HLA-DQ pairs (4 each), HLA-A\*24:02 (4)…
  → a strong allele imbalance that the splits must account for.
- **Peptide length:** 9mer ×44, 10mer ×17, 13mer ×13, 8mer ×6, 11mer ×6, 15mer ×1.
- **TCRs:** 50 unique names; several recur across many crystals (A6 ×8, 1G4 ×6,
  TK3 ×6, MEL5 ×5, LC13/DMF5/BM3.3/42F3 ×3) — the same TCR in train *and* test is a
  leakage risk the splits must break.
- **Affinity:** `DeltaG_kcal_per_mol` in 580/697 rows, `Delta_DeltaG` in 459/697 —
  enables the "does docking quality track measured affinity?" shortcoming cut.

Each positive is one row: `label=1`, `ground_truth_path = structures/true_pdb/<PDB>.pdb`,
`modelled_path` filled per docking method. One positive per unique crystal (WT form)
to avoid counting the same complex many times via its mutants.

### 1.2 Negatives — shuffled ATLAS

A negative is a **non-cognate TCR⊕pMHC pairing** (a real TCR with a peptide/MHC it
does not bind). Negatives have **no native complex** → they feed *discrimination*
only (a good method should fail to confidently dock them), never DockQ.

**Ready-made seed set:** `atlas_nonbinder_pairs.csv` — 229 pairs, each a real ATLAS
TCR (`TCR_true_PDB`, with `seq_tcr_alpha/beta`) matched to a decoy peptide/pMHC
(`Decoy_true_PDB`, `Decoy_PEPseq`, `seq_mhc_heavy/light`, `seq_peptide`). Built by
`non_binder_sequence_pairs.py`: swap the pMHC to another ATLAS entry of the **same
MHC *locus*** (`MHC_type = MHCname.split("*")[0]`, i.e. HLA-A/HLA-B — **not** the
full allele) and **same peptide length**, excluding real binder triples, ≤3
decoys/TCR (seed 42). Covers 36 TCRs; decoy peptide lengths 9 (149), 10 (65), 8
(12), 13 (3).

> **Locus- vs allele-restricted (important).** The matching is **locus-level**, so
> this set is *not* strictly HLA-restricted — though in practice **157/229 (69 %)
> are same-allele** (because HLA-A\*02:01 dominates) and 70/229 are same-locus /
> different-allele. A **strictly same-allele** ATLAS tier is a one-line change
> (match on full `MHCname`). Ready-made strictly-same-allele sets already exist for
> the **TCR3d** collection: `TCR3d_datasets/negative_pairs_same_HLA.csv` (2,370,
> `matched_on=MHC_allele`), `…_classI.csv` (2,150), `lilli_negative_same_MHC_allele.tsv`
> (973).

**Three decoy difficulty tiers** (builder emits `decoy_tier`):

| tier | construction | what it forces |
|---|---|---|
| `easy` | TCR × random pMHC of a **different allele & peptide** | baseline separability |
| `same_allele` | TCR × **different peptide, same MHC allele** (= the seed file) | read the *peptide*, not just the MHC frame |
| `swap` | swap cognate partners **within an allele group**, matched on peptide length | remove trivial length/allele cues |

**Decoy hygiene (mandatory):**
- **No accidental binders.** Filter every candidate TCR×peptide pair against known
  cognate pairs (VDJdb + IEDB + McPAS) before accepting it as a negative. Reuse
  `kinapse/experiments/binder_finder_vdjdb/make_negatives.py` and the Graphormer
  `pyrosetta_bindingvs_nonbinding/*` scripts (existing negative builders).
- **Two input representations per pair:** sequences (for co-folding) *and*
  separated subunit PDBs `tcr_path`/`pmhc_path` (for classical/AI docking), the
  latter taken from the TCR's and the decoy-pMHC's source crystals.
- **Report the ratio.** Default 1:1 positives:negatives for a clean AUROC; also
  report a realistic enrichment setting (1:10+).

---

## 2. Splits (leakage-aware evaluation)

TCR–pMHC generalisation is dominated by information leakage, so every metric is
reported under **several split schemes**, not one. Splits are defined over the 87
positive crystals; **each negative inherits the fold of its source** (see §2.2).

| scheme | group key | holds out | tests | ATLAS caveat |
|---|---|---|---|---|
| **Random** (5-fold / 80-20) | — | random complexes | upper bound / sanity | — |
| **Leave-one-epitope-out** (LOEO) | `peptide_seq` (57 unique) | all crystals of a peptide | peptide generalisation | some peptides have 1 crystal |
| **Leave-one-allele-out** (LOAO) | `mhc_allele` (21 unique) | all crystals of an allele | MHC generalisation | A\*02:01 holdout removes ~39 % of data — report it separately |
| **Leave-one-TCR-out / -cluster-out** (LOTO) | TCR identity, or CDR3β ≥ 90 % clusters | all crystals of a TCR(-cluster) | TCR generalisation | A6/1G4/TK3 recur → clustering essential |
| **Time / template cut-off** | PDB deposition date | PDBs after a model's training cut-off | **co-folding memorisation** | AF3 cut-off ~2021-09; Boltz/Chai later — per-model |
| **Redundancy-reduced** | combined TCR+pMHC identity cluster | near-duplicate complexes | inflation control | collapse A6-series etc. to representatives |

**Recommended reporting.** Headline numbers under **LOEO** and **LOTO** (the
honest generalisation settings); random as an upper bound; LOAO and the per-model
time cut-off as diagnostics in the shortcomings analysis. Because ATLAS is small
(87), use **k-fold cross-validation within each scheme** (every complex is tested
once) rather than a single held-out split, and report mean ± spread across folds.

### 2.1 Why the imbalance matters
With A\*02:01 at ~39 % of crystals, a model can score well on a random split just by
memorising the A\*02:01 groove. LOAO with A\*02:01 held out is the stress test; keep it
as its own reported fold rather than averaging it away.

### 2.2 Assigning negatives to folds
A decoy is built from a TCR source and a pMHC source. To prevent a held-out
epitope/allele/TCR leaking back in through a negative:
- **LOEO:** a negative joins the test fold iff its **decoy peptide** is the held-out
  epitope; negatives whose decoy peptide is in train stay in train.
- **LOAO:** group negatives by the **decoy MHC allele**.
- **LOTO:** a negative joins the test fold iff its **TCR source** is a held-out TCR.
- Discrimination AUROC/AUPRC is computed **within each test fold** (positives vs
  negatives of that fold), then averaged across folds.

### 2.3 Manifest columns that drive splits
`split` (assigned fold/scheme tag), plus the grouping keys already in the manifest:
`mhc_allele`, `mhc_class`, `epitope`/`peptide_seq`, `tcr_name`, `decoy_tier`.
`dockbench/build_dataset.py --split {random,loeo,loao,loto}` writes the `split`
column for a chosen scheme (`dockbench.build_dataset.assign_split`), so a run is
reproducible.

---

## 3. Complementary datasets

ATLAS is small (87 crystals) and has **no experimental negatives**. To stress
**co-folding** at scale and to get *real* (not shuffled) non-binders, we add three
sequence-centric datasets. All are present on disk.

### 3.1 Role: sequence → discrimination (why these fit co-folding)
Co-folding models take **sequences** in and emit a complex + a confidence
(ipTM/pTM/pLDDT/pDockQ, or a Boltz-2 affinity). Sequence-only datasets have **no
native structure**, so they cannot score reconstruction (DockQ/iRMSD) — but they
*can* drive the headline **discrimination** metric: fold the cognate pair and a
non-cognate pair, and ask whether the model is more confident on the real one. They
are 100–10,000× larger than ATLAS, so they are where co-folding discrimination is
actually powered. Reconstruction stays ATLAS-only; discrimination spans ATLAS +
these.

### 3.2 VDJdb (v2) — large binder catalogue (positive-only)
- Slim export `/mnt/larry/lilian/DATA/vdjdb/vdjdb.slim.txt` — **24,045 rows**, cols
  `gene, cdr3, species, antigen.epitope, antigen.gene, antigen.species, complex.id,
  v.segm, j.segm, v.end, j.start, mhc.a, mhc.b, mhc.class, reference.id, vdjdb.score`.
- v2 raw release (2023-06-01) at `…/seqeunce_only_data/VDJDB/from_VDJDB_download/`:
  `vdjdb.txt` (**92,771 rows**, v2 schema: `web.method` + nested `meta` JSON +
  `cdr3fix`), `vdjdb_full.txt` (**62,177** paired α/β). User-stitched full-length
  chains in `vdjdb_fullTCR.csv` (**80,739 rows**, `fullTCR_A/fullTCR_B` via stitchr)
  — directly usable as co-folding input.
- Species: human 19.7k / mouse 3.0k / macaque 1.4k. **MHC class I ~23k, II ~1k.**
- **Key caveat:** VDJdb is **binders only**; `vdjdb.score` is *curation confidence*
  (0–3), **not** a binding label. → negatives must be shuffled/hard-mined (reuse
  `kinapse/experiments/binder_finder_vdjdb/make_negatives.py`, §3.6).
- *Not* purely sequence: `…/VDJDB_MHC1_human_TCRBuilder[_aligned_fixed]/` holds
  **~22.6k modelled TCR PDBs** (MHC-I human) — usable as docking inputs, not natives.

### 3.3 IEDB binding + activation — curated, **has verified negatives**
- `/mnt/ssd2tb/lilian/SMD_TCR_pMHC_project/IEDB_dataset_binding_activation/iedb_tcr_filtered_structured.json`
  — **111 TCR entries** (built from the IEDB `tcr_search` API). Per entry: α/β CDR1/2/3
  (full chains often null), `pdb_id` (**every entry has a crystal**), and `assays[]`
  with `qualitative_measure`, `mhc_allele`, `mhc_class`, `peptide_sequence`.
- Outcomes: Positive 111 · Positive-Low 30 · -High 18 · -Intermediate 17 ·
  **Negative 19** → **19 experimentally-tested non-binders.** Assays span binding
  (x-ray, KD/SPR, tetramer) *and* activation (cytotoxicity, IL-2/IFNγ release).
- MHC class **I 49 / II 33 / non-classical 29**; 80 human. **Scale: tiny** (111).
- Ready co-folding predictions exist: `/mnt/larry/lilian/DATA/IMMREP2026_tfold/`
  has `iedb_tasks.json` (84 tFold tasks, chains A/B/M/N/P), `iedb_bound/` (84 folded
  complexes), plus the IMMREP `tasks_bound/unbound` (2,636 each) and AF3 models.

### 3.4 TRAIT / 10x dextramer omics — the "ATLAS omics" with verified non-binders
`/mnt/larry/lilian/DATA/TRAIT/` is the user's processing of **10x Genomics
pMHC-dextramer** single-cell data (`NC` = negative-control peptides). This is the
**omics-scale set with verified non-binders**.
- `OMICS_DATA_TRAIT/` — 50 pMHC × {pos, neg} = 100 TSVs. Header `Donor pMHC TRAV TRAJ
  CDR3a TRBV TRBD TRBJ CDR3b Binding Count`, where **`Binding ∈ {Binding,
  Non-binding}`** is the experimental dextramer call. **~20,251 binders /
  ~3,342,225 non-binders.**
- `omics_processed/` — full-length chains stitched (stitchr/thimble):
  `…augmented.tsv` adds `TRA_full_aa, TRB_full_aa, pMHC_hla, pMHC_peptide, MHC_A_seq,
  MHC_B_seq` → co-folding-ready.
- `omics_tfold_subsets/` — 51 pMHC dirs of **tFold-predicted complexes**, 3 sampling
  strategies (`random`, `highest_count`, `germline_balanced`), each with
  `candidates_{pos,neg}.csv` + `pos/`+`neg/` PDBs (~3k per subset).
- MHC **class I only, human (HLA-A)**. Massive, realistically imbalanced (~1:165
  pos:neg). → the primary large **real-negative** discrimination benchmark for
  co-folding, but single-class-I and dextramer-noisy (UMI-threshold calls).

### 3.5 Structural complements (for reconstruction beyond ATLAS)
If more *native structures* are wanted for reconstruction metrics:
- **TCR3d collection** `/mnt/larry/lilian/DATA/TCR3d_datasets/` —
  `positive_complex_metadata.csv` = **271 unique TCR–pMHC crystals** (241 class I,
  30 class II), cleaned PDBs in `TCR_complexes_classI/` (271) / `classII/` (90), with
  prebuilt same-HLA negatives (`negative_pairs_same_HLA.csv`) and DFMDock/DiffDock-PP
  baselines. A natural ~3× expansion of the ATLAS positive set (no affinity mutants,
  but broader complex coverage).

### 3.6 Verified vs inferred negatives (the decision that matters)
| negative type | source | pro | con |
|---|---|---|---|
| **shuffled / inferred** | ATLAS `atlas_nonbinder_pairs.csv`; VDJdb hard-mined | unlimited, matched (same allele / length) | may be an *accidental* real binder; "not recorded to bind" ≠ "non-binder" |
| **verified (experimental)** | IEDB `Negative` (19); 10x/TRAIT `Non-binding` (~3.3M) | ground-truth negatives | IEDB tiny; 10x = class-I-only + dextramer noise |

How the existing negatives are built (reuse, don't reinvent):
- **ATLAS** `non_binder_sequence_pairs.py` → swap the pMHC within **same MHC type +
  same peptide length**, exclude existing binder triples, ≤3 decoys/TCR (seed 42) →
  `atlas_nonbinder_pairs.csv` (229). `make_nonbinders_tfold.py` folds them to 3D.
- **VDJdb** `kinapse/.../binder_finder_vdjdb/make_negatives.py` → same-MHC,
  different-peptide hard negatives with `--length-matched` / `--exclude-looser-binders`;
  explicitly flags them as *inferred, not verified*.

**Recommendation.** Use **shuffled ATLAS** as the controlled core (matched, with
natives for the positives). Add **TRAIT/10x** as a large real-negative discrimination
track for co-folding (class I), and **IEDB negatives** as a small gold-standard spot
check. Keep verified and inferred negatives in **separate reported tracks** — never
pool them into one AUROC.

---

## 4. Dataset summary

| dataset | path | seq / struct | native 3D? | **verified non-binders** | MHC class | scale | benchmark role |
|---|---|---|---|---|---|---|---|
| **ATLAS-TCR** (positives) | `/mnt/larry/.../ATLAS` | structural + affinity | ✅ | ❌ (binders/mutants) | I + II | 87 crystals / 697 rows | **reconstruction** + positive label |
| **Shuffled ATLAS** (negatives) | `ATLAS/atlas_nonbinder_pairs.csv` | seq (+tFold PDBs) | ❌ | ❌ (inferred) | I + II | 229 pairs | core **discrimination** decoys |
| **VDJdb v2** | `/mnt/larry/.../vdjdb`, `…/VDJDB` | sequence-only | ❌ | ❌ (positive-only) | I (~23k) + II (~1k) | 24k slim / 93k raw | co-folding binder catalogue (needs shuffled negs) |
| VDJdb TCRBuilder models | `…/VDJDB_MHC1_human_TCRBuilder*` | structural (modelled TCR) | ❌ (model, not native) | ❌ | I, human | ~22.6k PDBs | docking subunit inputs |
| **IEDB binding+activation** | `/mnt/ssd2tb/.../IEDB_dataset_binding_activation` | seq + crystal per TCR | ✅ (pdb_id each) | ✅ **19 Negative** | I + II + non-classical | 111 TCRs | gold-standard verified-negative spot check |
| **TRAIT / 10x omics** ("ATLAS omics") | `/mnt/larry/.../TRAIT` | both (tables + tFold PDBs) | tFold-predicted | ✅ **~3.3M Non-binding** | I, human HLA-A | ~20k pos / ~3.3M neg | large real-negative **co-folding discrimination** track |
| TCR3d crystals | `/mnt/larry/.../TCR3d_datasets` | structural | ✅ | ❌ (prebuilt shuffled) | I (241) + II (30) | 271 crystals | reconstruction expansion (+same-HLA negatives) |
| IMMREP2026 tFold/AF3 | `/mnt/larry/.../IMMREP2026_tfold` | structural (predictions) | predicted | n/a | mostly I | 84 IEDB + 2,636 | ready co-folding outputs to score |

**In one line:** reconstruction is scored on **ATLAS** (optionally + TCR3d);
discrimination is scored on **shuffled ATLAS** (controlled) and **TRAIT/10x +
IEDB** (verified), reported as separate tracks and never pooled.

