"""Build a benchmark manifest from ATLAS positives + shuffled negatives (+ splits).

    python -m dockbench.build_dataset --out data/manifest.csv
    python -m dockbench.build_dataset --out data/manifest.csv --with-sequences --split loeo
    python -m dockbench.build_dataset --out data/selftest.csv --self-test --pos-only
    python -m dockbench.build_dataset --out data/manifest.csv --neg-csv data/atlas_negatives.csv

Positives: `atlas_real_structures.tsv` -> bound crystals in `structures/true_pdb/`
(:func:`dockbench.datasets.load_atlas_positives`). Negatives: the ready-made
`atlas_nonbinder_pairs.csv`, or a `--neg-csv` produced by
`python -m dockbench.make_atlas_negatives` (:func:`dockbench.datasets.load_atlas_negatives`).

The manifest follows plan.md §2.4 — one row per `(sample, model)` = the triple
{ground_truth, modelled, label}, plus co-folding sequence columns:

  tcr_alpha_seq, tcr_beta_seq, mhc_seq, mhc_light_seq, peptide_seq

`--with-sequences` extracts positives' sequences from the crystal with kinapse
(~8 s/structure; negatives already carry sequences). `--self-test` sets positives'
modelled_path to their own native (DockQ ~ 1 smoke test). `--split` assigns a
leakage-aware fold (docs/datasets.md §2).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from .datasets import ATLAS_DIR, load_atlas_negatives, load_atlas_positives

MANIFEST_COLS = [
    "sample_id", "model", "label", "source", "split",
    "ground_truth_path", "modelled_path", "tcr_path", "pmhc_path",
    "tcr_alpha_seq", "tcr_beta_seq", "mhc_seq", "mhc_light_seq", "peptide_seq",
    "mhc_class", "mhc_allele", "epitope", "tcr_name", "decoy_tier",
]


def assign_split(df: pd.DataFrame, scheme: str, folds: int, seed: int) -> pd.DataFrame:
    """Leakage-aware fold assignment; negatives follow their decoy's group."""
    df = df.copy()
    df["split"] = ""
    pos = df["label"] == 1
    if scheme == "random":
        cid = df["ground_truth_path"].where(df["ground_truth_path"].astype(bool), df["sample_id"])
        df["split"] = cid.map(lambda v: f"random:fold{int(hashlib.md5(f'{seed}:{v}'.encode()).hexdigest(), 16) % folds}")
        return df
    key = {"loeo": "epitope", "loao": "mhc_allele", "loto": "tcr_name"}[scheme]
    df["split"] = scheme + ":" + df[key].astype(str)
    return df


def build(atlas_dir=ATLAS_DIR, self_test=False, pos_only=False, with_sequences=False,
          neg_csv=None, neg_limit=None, split=None, folds=5, seed=0) -> pd.DataFrame:
    pos = load_atlas_positives(atlas_dir, with_sequences=with_sequences)
    pos["model"] = "native" if self_test else ""
    pos["modelled_path"] = pos["ground_truth_path"] if self_test else ""
    print(f"positives: {len(pos)} crystals")

    parts = [pos]
    if not pos_only:
        neg = load_atlas_negatives(atlas_dir, neg_csv=neg_csv)
        if neg_limit:
            neg = neg.head(neg_limit)
        print(f"negatives: {len(neg)} decoys" + (f"  (from {neg_csv})" if neg_csv else ""))
        if len(neg):
            parts.append(neg)

    manifest = pd.concat(parts, ignore_index=True)
    manifest = manifest.reindex(columns=MANIFEST_COLS).fillna("")
    if split:
        manifest = assign_split(manifest, split, folds, seed)
        print(f"split={split}: {manifest['split'].nunique()} folds")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas-dir", default=ATLAS_DIR)
    ap.add_argument("--out", required=True)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--pos-only", action="store_true")
    ap.add_argument("--with-sequences", action="store_true", help="extract positives' co-folding seqs (kinapse)")
    ap.add_argument("--neg-csv", default=None, help="negatives CSV (from make_atlas_negatives); else atlas_nonbinder_pairs.csv")
    ap.add_argument("--neg-limit", type=int, default=None)
    ap.add_argument("--split", choices=["random", "loeo", "loao", "loto"], default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    manifest = build(a.atlas_dir, self_test=a.self_test, pos_only=a.pos_only,
                     with_sequences=a.with_sequences, neg_csv=a.neg_csv,
                     neg_limit=a.neg_limit, split=a.split, folds=a.folds, seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(manifest)} rows: "
          f"{int((manifest.label == 1).sum())} pos / {int((manifest.label == 0).sum())} neg)")


if __name__ == "__main__":
    main()
