"""Manifest IO + evaluation runner + CLI.

The evaluator consumes one manifest CSV — one row per ``(sample, model)`` triple of
*ground truth / modelled / label* — runs the chosen metrics, writes a tidy
``per_complex.csv``, then writes each dataset-level summary (discrimination, success).

    python -m dockbench.evaluate run manifest.csv --metrics default --out results/
    python -m dockbench.evaluate list
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from . import metrics as M

CONFIDENCE_FIELDS = ["iptm", "ptm", "plddt", "interface_plddt", "interface_pae",
                     "pdockq", "pdockq2", "ranking_score", "affinity", "haddock_score",
                     "rosetta_isc", "cluster_size", "energy"]

IDENTITY_FIELDS = ["mhc_class", "mhc_allele", "epitope", "peptide_seq", "tcr_name",
                   "alpha_germline", "beta_germline", "decoy_tier"]


# --- structure IO (cif -> pdb, since kinapse parses only PDB) ----------------

def to_pdb(path: str, cache_dir: Optional[str] = None) -> str:
    p = Path(path)
    if p.suffix.lower() in (".pdb", ".ent"):
        return str(p)
    if p.suffix.lower() not in (".cif", ".mmcif"):
        return str(p)
    out = (Path(cache_dir) if cache_dir else p.parent) / (p.stem + ".pdb")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_mtime >= p.stat().st_mtime:
        return str(out)
    errs = []
    try:
        import gemmi
        st = gemmi.read_structure(str(p)); st.setup_entities(); st.write_pdb(str(out))
        return str(out)
    except Exception as e:  # noqa: BLE001
        errs.append(f"gemmi:{e}")
    try:
        import biotite.structure.io.pdb as pdb
        import biotite.structure.io.pdbx as pdbx
        f = pdbx.CIFFile.read(str(p)); arr = pdbx.get_structure(f, model=1)
        of = pdb.PDBFile(); of.set_structure(arr); of.write(str(out))
        return str(out)
    except Exception as e:  # noqa: BLE001
        errs.append(f"biotite:{e}")
    try:
        from Bio.PDB import MMCIFParser, PDBIO
        s = MMCIFParser(QUIET=True).get_structure(p.stem, str(p))
        io = PDBIO(); io.set_structure(s); io.save(str(out))
        return str(out)
    except Exception as e:  # noqa: BLE001
        errs.append(f"biopython:{e}")
    raise RuntimeError(f"cif->pdb failed for {path}: {' | '.join(errs)}")


# --- one manifest row --------------------------------------------------------

@dataclass
class Entry:
    sample_id: str
    model: str
    label: int
    source: str = ""
    split: str = ""
    ground_truth_path: Optional[str] = None
    modelled_path: Optional[str] = None
    tcr_path: Optional[str] = None
    pmhc_path: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    cache_dir: Optional[str] = None
    _c: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def has_native(self):
        return bool(self.ground_truth_path) and Path(self.ground_truth_path).exists()

    @property
    def has_model(self):
        return bool(self.modelled_path) and Path(self.modelled_path).exists()

    def model_pdb(self):
        if "m" not in self._c:
            if not self.has_model:
                raise FileNotFoundError(f"{self.sample_id}: modelled_path missing")
            self._c["m"] = to_pdb(self.modelled_path, self.cache_dir)
        return self._c["m"]

    def native_pdb(self):
        if "n" not in self._c:
            if not self.has_native:
                raise FileNotFoundError(f"{self.sample_id}: ground_truth_path missing")
            self._c["n"] = to_pdb(self.ground_truth_path, self.cache_dir)
        return self._c["n"]

    def confidence(self) -> Dict[str, float]:
        if "conf" in self._c:
            return self._c["conf"]
        conf = {}
        for k in CONFIDENCE_FIELDS:
            v = self.meta.get(k)
            if v is not None and str(v) != "" and not (isinstance(v, float) and pd.isna(v)):
                try:
                    conf[k] = float(v)
                except (TypeError, ValueError):
                    pass
        if self.modelled_path:
            mp = Path(self.modelled_path)
            for cand in (mp.with_suffix(mp.suffix + ".json"), mp.with_suffix(".json")):
                if cand.exists():
                    try:
                        data = json.loads(cand.read_text())
                        for k in CONFIDENCE_FIELDS:
                            if k in data and k not in conf:
                                conf[k] = float(data[k])
                    except Exception:  # noqa: BLE001
                        pass
                    break
        self._c["conf"] = conf
        return conf


def load_manifest(path, cache_dir=None, models=None) -> List[Entry]:
    df = pd.read_csv(path)
    if models:
        df = df[df["model"].isin(models)]
    known = {"sample_id", "model", "label", "source", "split", "ground_truth_path",
             "modelled_path", "tcr_path", "pmhc_path"}
    entries = []
    for _, r in df.iterrows():
        meta = {k: r[k] for k in df.columns if k not in known}

        def g(c, d=None):
            v = r[c] if c in df.columns else d
            return None if (isinstance(v, float) and pd.isna(v)) else v

        entries.append(Entry(
            sample_id=str(r["sample_id"]), model=str(g("model", "unknown")),
            label=int(g("label", 0) or 0), source=str(g("source", "") or ""),
            split=str(g("split", "") or ""), ground_truth_path=g("ground_truth_path"),
            modelled_path=g("modelled_path"), tcr_path=g("tcr_path"),
            pmhc_path=g("pmhc_path"), meta=meta, cache_dir=cache_dir))
    return entries


# --- runner ------------------------------------------------------------------

def _row(e: Entry, complex_metrics) -> Dict[str, object]:
    row = {"sample_id": e.sample_id, "model": e.model, "label": e.label,
           "source": e.source, "split": e.split}
    for k in IDENTITY_FIELDS:
        if k in e.meta:
            row[k] = e.meta[k]
    for m in complex_metrics:
        if getattr(m, "needs_native", False) and not e.has_native:
            row[f"{m.name}__status"] = "skip_no_native"
            continue
        t0 = time.perf_counter()
        try:
            for k, v in (m.compute(e) or {}).items():
                row[f"{m.name}__{k}"] = v
            row[f"{m.name}__status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            row[f"{m.name}__status"] = f"error:{type(exc).__name__}"
            row[f"{m.name}__error"] = str(exc)[:300]
            traceback.print_exc()
        row[f"{m.name}__runtime_s"] = round(time.perf_counter() - t0, 3)
    return row


def run_benchmark(manifest, metrics=("default",), out_dir="results", resume=True,
                  models=None, cache_dir=None, limit=None) -> Dict[str, pd.DataFrame]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    pc_path = out / "per_complex.csv"
    cms, dms = M.resolve(list(metrics))
    entries = load_manifest(manifest, cache_dir=cache_dir, models=models)
    if limit:
        entries = entries[:limit]

    existing, done = None, set()
    if resume and pc_path.exists():
        existing = pd.read_csv(pc_path)
        done = set(existing["sample_id"].astype(str))

    rows = []
    for i, e in enumerate(entries, 1):
        if e.sample_id in done:
            continue
        print(f"[{i}/{len(entries)}] {e.sample_id} ({e.model}, label={e.label})")
        rows.append(_row(e, cms))

    new = pd.DataFrame(rows)
    table = pd.concat([existing, new], ignore_index=True) if existing is not None else new
    table.to_csv(pc_path, index=False)
    print(f"wrote {pc_path} ({len(table)} rows)")

    results = {"per_complex": table}
    for dm in dms:
        try:
            df = dm.compute(table)
        except Exception as exc:  # noqa: BLE001
            print(f"dataset metric {dm.name} failed: {exc}")
            continue
        if df is not None and len(df):
            df.to_csv(out / f"{dm.name}.csv", index=False)
            print(f"wrote {out / f'{dm.name}.csv'} ({len(df)} rows)")
            results[dm.name] = df
    return results


# --- CLI ---------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(prog="dockbench.evaluate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="evaluate a manifest")
    r.add_argument("manifest")
    r.add_argument("--metrics", default="default", help="set name or comma list")
    r.add_argument("--out", default="results")
    r.add_argument("--models", default=None)
    r.add_argument("--cache-dir", default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--no-resume", action="store_true")

    sub.add_parser("list", help="list registered metrics")

    a = p.parse_args(argv)
    if a.cmd == "list":
        cm, dm = M.all_metrics()
        print("complex-level:")
        for n, c in cm.items():
            print(f"  {n:<12}{'[native]' if c.needs_native else '':<9} {c.description}")
        print("dataset-level:")
        for n, c in dm.items():
            print(f"  {n:<12}{'':<9} {c.description}")
        print(f"\nsets: {list(M.METRIC_SETS)}")
        return
    run_benchmark(a.manifest, metrics=[s.strip() for s in a.metrics.split(",")],
                  out_dir=a.out, resume=not a.no_resume,
                  models=[m.strip() for m in a.models.split(",")] if a.models else None,
                  cache_dir=a.cache_dir, limit=a.limit)


if __name__ == "__main__":
    main()
