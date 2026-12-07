"""Generate shuffled TCR-pMHC NON-binder pairs from ATLAS, in three difficulty tiers.

Reproducible generator for the benchmark negatives (plan.md §2.2). A negative is a
real ATLAS TCR paired with a non-cognate pMHC (both drawn from structure-backed
ATLAS crystals, so each has coordinates for the docking track and sequences for the
co-folding track).

Tiers:
  easy         TCR x pMHC of a DIFFERENT MHC allele AND different peptide (random)
  same_allele  TCR x different peptide on the SAME MHC allele                 (hard)
  swap         same allele, matched on peptide length, different peptide (very hard)

Binder hygiene: a candidate (TCR, peptide) is dropped if that TCR is recorded to
bind that peptide ANYWHERE in the full ATLAS table (all 697 rows, not just the
structure subset) — so a "negative" is never an accidental binder. Optionally also
drop pairs from an extra known-binder CSV (VDJdb/IEDB/McPAS export), matched on
(tcr_name, peptide) or (peptide) — see --extra-binders.

    python -m dockbench.make_atlas_negatives --out data/atlas_negatives.csv
    python -m dockbench.make_atlas_negatives --out data/atlas_negatives.csv \
        --tiers same_allele,swap --per-tcr 3 --seed 42 --with-sequences

This reproduces/extends the ready-made `atlas_nonbinder_pairs.csv` (which is the
`same_allele`-ish, locus-matched tier). With --with-sequences, TCR α/β are pulled
from the TCR's source crystal and MHC/peptide/β2m from the decoy's source crystal
via kinapse (each crystal annotated once, cached).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import ATLAS_DIR, _find_pdb, mhc_class

ALL_TIERS = ("easy", "same_allele", "swap")


def _known_binders(atlas_dir: Path) -> set:
    """All (TCRname, peptide) pairs recorded as binders in the FULL ATLAS table."""
    df = pd.read_csv(atlas_dir / "ATLAS.tsv", sep="\t", na_values=["\\N"], dtype=str)
    return {(str(r.TCRname), str(r.PEPseq)) for r in df.itertuples()
            if pd.notna(r.TCRname) and pd.notna(r.PEPseq)}


def _structure_entries(atlas_dir: Path) -> pd.DataFrame:
    """Structure-backed ATLAS crystals, one row per true_PDB."""
    df = pd.read_csv(atlas_dir / "atlas_real_structures.tsv", sep="\t", na_values=["\\N"], dtype=str)
    df = df.dropna(subset=["true_PDB", "MHCname", "PEPseq"]).drop_duplicates("true_PDB").copy()
    df["pep_len"] = df.PEPseq.str.len()
    return df[["TCRname", "MHCname", "PEPseq", "true_PDB", "pep_len"]].reset_index(drop=True)


def _candidates(tier: str, tcr_row, pool: pd.DataFrame, cognate_peps: set, binders: set):
    """Decoy pMHC rows valid for `tcr_row` under `tier`'s rule (binder-filtered)."""
    c = pool
    if tier == "easy":
        c = c[(c.MHCname != tcr_row.MHCname) & (~c.PEPseq.isin(cognate_peps))]
    elif tier == "same_allele":
        c = c[(c.MHCname == tcr_row.MHCname) & (c.PEPseq != tcr_row.PEPseq)]
    elif tier == "swap":
        c = c[(c.MHCname == tcr_row.MHCname) & (c.pep_len == tcr_row.pep_len) & (c.PEPseq != tcr_row.PEPseq)]
    # never an accidental known binder, and never the TCR's own source structure
    c = c[c.true_PDB != tcr_row.true_PDB]
    c = c[~c.apply(lambda d: (tcr_row.TCRname, d.PEPseq) in binders, axis=1)]
    return c


def generate(atlas_dir=ATLAS_DIR, tiers=ALL_TIERS, per_tcr=3, seed=42,
             extra_binders=None) -> pd.DataFrame:
    atlas = Path(atlas_dir)
    pool = _structure_entries(atlas)
    binders = _known_binders(atlas)
    if extra_binders:
        ex = pd.read_csv(extra_binders, dtype=str)
        tcol = next((c for c in ("tcr_name", "TCRname", "cdr3") if c in ex.columns), None)
        pcol = next((c for c in ("peptide", "epitope", "PEPseq", "antigen.epitope") if c in ex.columns), None)
        if tcol and pcol:
            binders |= {(str(a), str(b)) for a, b in zip(ex[tcol], ex[pcol])}
        elif pcol:  # peptide-only blacklist: drop any TCR paired with these peptides
            binders |= {(t, str(p)) for t in pool.TCRname.unique() for p in ex[pcol]}

    rng = np.random.default_rng(seed)
    true_pdb = atlas / "structures" / "true_pdb"
    # cognate peptides per TCR (across all its structures) — for the "easy" filter
    cog = pool.groupby("TCRname").PEPseq.agg(set).to_dict()

    rows = []
    for t in pool.itertuples(index=False):
        for tier in tiers:
            cand = _candidates(tier, t, pool, cog.get(t.TCRname, set()), binders)
            if len(cand) == 0:
                continue
            take = cand.iloc[rng.choice(len(cand), size=min(per_tcr, len(cand)), replace=False)]
            matched_on = {"easy": "random", "same_allele": "MHC_allele",
                          "swap": "MHC_allele+pep_len"}[tier]
            for d in take.itertuples(index=False):
                rows.append({
                    "TCRname": t.TCRname, "TCR_true_PDB": t.true_PDB,
                    "cognate_MHCname": t.MHCname, "cognate_PEPseq": t.PEPseq,
                    "Decoy_MHCname": d.MHCname, "Decoy_true_PDB": d.true_PDB,
                    "Decoy_PEPseq": d.PEPseq, "pep_len": d.pep_len,
                    "mhc_class": mhc_class(d.MHCname), "tier": tier, "matched_on": matched_on,
                    "tcr_path": _find_pdb(true_pdb, t.true_PDB) or "",
                    "pmhc_path": _find_pdb(true_pdb, d.true_PDB) or "",
                })
    out = pd.DataFrame(rows).drop_duplicates(
        subset=["TCRname", "TCR_true_PDB", "Decoy_true_PDB", "Decoy_PEPseq", "tier"])
    return out.reset_index(drop=True)


def attach_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Add co-folding sequences: TCR α/β from the TCR crystal, MHC/pep/β2m from decoy."""
    from .datasets import annotate_complex

    df = df.copy()
    cols = ["seq_tcr_alpha", "seq_tcr_beta", "seq_mhc_heavy", "seq_mhc_light", "seq_peptide"]
    for c in cols:
        df[c] = None
    for i, r in df.iterrows():
        try:
            tcr = annotate_complex(r["tcr_path"]) if r["tcr_path"] else {}
            pmhc = annotate_complex(r["pmhc_path"]) if r["pmhc_path"] else {}
        except Exception:  # noqa: BLE001
            continue
        df.at[i, "seq_tcr_alpha"] = tcr.get("tcr_alpha_seq")
        df.at[i, "seq_tcr_beta"] = tcr.get("tcr_beta_seq")
        df.at[i, "seq_mhc_heavy"] = pmhc.get("mhc_seq")
        df.at[i, "seq_mhc_light"] = pmhc.get("mhc_light_seq")
        df.at[i, "seq_peptide"] = pmhc.get("peptide_seq") or r["Decoy_PEPseq"]
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas-dir", default=ATLAS_DIR)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiers", default=",".join(ALL_TIERS), help="comma list: easy,same_allele,swap")
    ap.add_argument("--per-tcr", type=int, default=3, help="max decoys per TCR per tier")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra-binders", default=None, help="CSV of known binders to also exclude")
    ap.add_argument("--with-sequences", action="store_true", help="attach co-folding seqs (slow; uses kinapse)")
    a = ap.parse_args(argv)

    tiers = tuple(t.strip() for t in a.tiers.split(",") if t.strip())
    df = generate(a.atlas_dir, tiers=tiers, per_tcr=a.per_tcr, seed=a.seed, extra_binders=a.extra_binders)
    print(f"generated {len(df)} negatives  |  per tier: {df.tier.value_counts().to_dict()}")
    if a.with_sequences:
        df = attach_sequences(df)
        print("attached co-folding sequences")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
