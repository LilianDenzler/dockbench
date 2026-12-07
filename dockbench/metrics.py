"""All benchmark metrics in one place.

Modular by a tiny registry: add a metric by writing a ``@complex_metric`` (one row
per sample x model) or ``@dataset_metric`` (one summary per model) function/class —
no other file changes. Metrics import kinapse lazily, so this module imports fine
without it; only *running* a kinapse-backed metric needs the ``kinapse`` env.

Output keys are namespaced ``<metric>__<key>`` in the table (done by the runner),
so the discrimination metric can tell confidence/interface/geometry scores apart.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

# --- registry ---------------------------------------------------------------

_COMPLEX: Dict[str, "ComplexMetric"] = {}
_DATASET: Dict[str, "DatasetMetric"] = {}


class ComplexMetric:
    name = "base"
    needs_native = False          # True => runner skips it on negatives
    description = ""

    def compute(self, entry) -> dict:  # pragma: no cover
        raise NotImplementedError


class DatasetMetric:
    name = "base"
    description = ""

    def compute(self, table: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError


def _register(reg):
    def deco(cls):
        reg[cls.name] = cls
        return cls
    return deco


def complex_metric(cls):
    return _register(_COMPLEX)(cls)


def dataset_metric(cls):
    return _register(_DATASET)(cls)


#: named metric sets for the CLI (``--metrics default``)
METRIC_SETS = {
    "fast": ["confidence", "interface", "geometry", "discrimination", "success"],
    "default": ["dockq", "structural", "geometry", "interface", "confidence",
                "discrimination", "success"],
    "all": ["dockq", "structural", "geometry", "interface", "confidence",
            "discrimination", "success"],
}


def resolve(names: List[str]):
    """Resolve names (or a set name) → (complex_metric_objs, dataset_metric_objs)."""
    if len(names) == 1 and names[0] in METRIC_SETS:
        names = METRIC_SETS[names[0]]
    cm, dm = [], []
    for n in names:
        if n in _COMPLEX:
            cm.append(_COMPLEX[n]())
        elif n in _DATASET:
            dm.append(_DATASET[n]())
        else:
            raise KeyError(f"unknown metric {n!r}. complex={list(_COMPLEX)} dataset={list(_DATASET)}")
    return cm, dm


def all_metrics():
    return dict(_COMPLEX), dict(_DATASET)


# --- complex-level metrics ---------------------------------------------------

_CAPRI = [(0.80, "High"), (0.49, "Medium"), (0.23, "Acceptable")]


def capri_class(dockq):
    if dockq is None or (isinstance(dockq, float) and np.isnan(dockq)):
        return None
    for lo, name in _CAPRI:
        if dockq >= lo:
            return name
    return "Incorrect"


@complex_metric
class DockQ(ComplexMetric):
    name = "dockq"
    needs_native = True
    description = "DockQ + Fnat/iRMSD/LRMSD and CAPRI class vs native (kinapse.scoring/ifscore)."

    def compute(self, entry):
        from kinapse.scoring import score_tcr_pmhc

        res = score_tcr_pmhc(entry.model_pdb(), native=entry.native_pdb(),
                             scorers="dockq", chain_map=entry.meta.get("chain_map") or None,
                             timeout=900.0)
        out = {k: res.get(f"dockq__{k}") for k in ("dockq", "irmsd", "lrmsd", "fnat")}
        out["capri"] = capri_class(out["dockq"])
        return out


@complex_metric
class Structural(ComplexMetric):
    name = "structural"
    needs_native = True
    description = "Per-CDR / framework Cα RMSD, 6-CDR iRMSD, HQ/MQ/AQ/LQ tier (kinapse.benchmarks)."

    def compute(self, entry):
        from kinapse.benchmarks import assign_tier, structural_agreement

        agr = structural_agreement(entry.model_pdb(), entry.native_pdb())
        if not agr:
            return {"tier": None}
        out = {k.replace("struct__", ""): v for k, v in agr.items()}
        out["tier"] = assign_tier(agr.get("struct__cdr_irmsd"))
        return out


_ANGLE_KEYS = ("incident_angle", "tilt_alpha_mhc", "tilt_beta_mhc", "dc_mhc_plane_angle",
               "theta_rA", "phi_rA", "theta_rB", "phi_rB",
               "alpha_cdr3_bend_deg", "beta_cdr3_bend_deg")


def _ang_diff(a, b):
    if a is None or b is None:
        return None
    try:
        d = abs(float(a) - float(b)) % 360.0
        return d if d <= 180.0 else 360.0 - d
    except (TypeError, ValueError):
        return None


@complex_metric
class Geometry(ComplexMetric):
    name = "geometry"
    needs_native = False   # geometry is defined for decoys too; adds *_err only if native
    description = "Docking angles (crossing/incident, tilt, CDR3 bend) + error vs native (kinapse.geometry)."

    def _geo(self, pdb):
        from kinapse.structures import TCRpMHC
        return TCRpMHC(input_pdb=pdb).docking_geometry()

    def compute(self, entry):
        geo = self._geo(entry.model_pdb())
        out = {k: geo.get(k) for k in _ANGLE_KEYS}
        for extra in ("d_alpha_mhc", "d_beta_mhc", "alpha_cdr3_apex_height_A",
                      "beta_cdr3_apex_height_A"):
            if extra in geo:
                out[extra] = geo[extra]
        if entry.has_native:
            try:
                ng = self._geo(entry.native_pdb())
                for k in _ANGLE_KEYS:
                    out[f"{k}_err"] = _ang_diff(geo.get(k), ng.get(k))
            except Exception:  # noqa: BLE001
                pass
        return out


def _iface_set(result):
    rec = set(result.rec_chains)
    s = set()
    for chain, residues in result.interface_residues.items():
        side = "rec" if chain in rec else "lig"
        for resnum, _ in residues:
            s.add((side, int(resnum)))
    return s


def _prf(pred, true):
    if not pred and not true:
        return 1.0, 1.0, 1.0
    tp = len(pred & true)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(true) if true else 0.0
    f = (2 * p * r / (p + r)) if (p + r) else 0.0
    return p, r, f


@complex_metric
class Interface(ComplexMetric):
    name = "interface"
    needs_native = False
    description = "Interface BSA/contacts/residue counts + native interface-residue P/R/F1 (kinapse)."

    def _iface(self, pdb):
        from kinapse.structures import TCRpMHC
        return TCRpMHC(input_pdb=pdb).interface(cutoff=5.0, with_bsa=True)

    def compute(self, entry):
        m = self._iface(entry.model_pdb())
        mset = _iface_set(m)
        out = {"bsa": m.bsa, "n_contacts": m.n_atom_contacts, "n_iface_res": len(mset),
               "n_rec_iface": sum(1 for s, _ in mset if s == "rec"),
               "n_lig_iface": sum(1 for s, _ in mset if s == "lig")}
        if entry.has_native:
            try:
                nset = _iface_set(self._iface(entry.native_pdb()))
                p, r, f = _prf(mset, nset)
                out.update(iface_precision=p, iface_recall=r, iface_f1=f)
                out["lig_iface_recall"] = _prf({x for x in mset if x[0] == "lig"},
                                               {x for x in nset if x[0] == "lig"})[1]
                out["rec_iface_recall"] = _prf({x for x in mset if x[0] == "rec"},
                                               {x for x in nset if x[0] == "rec"})[1]
            except Exception:  # noqa: BLE001
                pass
        return out


@complex_metric
class Confidence(ComplexMetric):
    name = "confidence"
    needs_native = False
    description = "Model self-confidence (ipTM/pTM/pLDDT/pDockQ/ranking/affinity) passthrough."

    def compute(self, entry):
        return dict(entry.confidence())


# --- dataset-level metrics ---------------------------------------------------

#: score keys where lower means a better binder (negated so higher = more "real")
LOWER_IS_BETTER = {"interface_pae", "haddock_score", "rosetta_isc", "energy", "affinity"}

_NATIVE_ONLY = ("dockq", "irmsd", "lrmsd", "fnat", "struct", "tier", "_err",
                "iface_precision", "iface_recall", "iface_f1",
                "lig_iface_recall", "rec_iface_recall", "capri")
_BOOKKEEPING = ("__status", "__error", "__runtime_s")
_CAND_NS = ("confidence", "interface", "geometry")


def _is_candidate(col):
    if "__" not in col or col.endswith(_BOOKKEEPING):
        return False
    if any(s in col.lower() for s in _NATIVE_ONLY):
        return False
    return col.split("__", 1)[0] in _CAND_NS


def _auroc(y, s):
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, s))
    except Exception:  # noqa: BLE001
        return None


def _auprc(y, s):
    try:
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(y, s))
    except Exception:  # noqa: BLE001
        return None


def _cohens_d(pos, neg):
    if len(pos) < 2 or len(neg) < 2:
        return None
    sp = np.sqrt(((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1))
                 / (len(pos) + len(neg) - 2))
    return 0.0 if sp == 0 else float((pos.mean() - neg.mean()) / sp)


@dataset_metric
class Discrimination(DatasetMetric):
    name = "discrimination"
    description = "Per-model, per-score real-vs-decoy AUROC/AUPRC/Cohen's d (overall, per tier, per target)."

    def compute(self, table):
        if "label" not in table.columns:
            return pd.DataFrame()
        cands = [c for c in table.columns if _is_candidate(c)]
        rows = []
        for model, sub in table.groupby("model"):
            for col in cands:
                orient = -1.0 if col.split("__", 1)[1] in LOWER_IS_BETTER else 1.0
                d = pd.DataFrame({"y": sub["label"].astype(int),
                                  "s": pd.to_numeric(sub[col], errors="coerce") * orient,
                                  "tier": sub.get("decoy_tier"),
                                  "allele": sub.get("mhc_allele")}).dropna(subset=["s"])
                pos = d.loc[d.y == 1, "s"].to_numpy()
                neg = d.loc[d.y == 0, "s"].to_numpy()
                if len(pos) < 1 or len(neg) < 1:
                    continue
                row = {"model": model, "score": col, "n_pos": len(pos), "n_neg": len(neg),
                       "auroc": _auroc(d.y, d.s), "auprc": _auprc(d.y, d.s),
                       "cohens_d": _cohens_d(pos, neg),
                       "pos_mean": float(pos.mean()), "neg_mean": float(neg.mean())}
                if d["tier"].notna().any():
                    for tier, td in d.groupby("tier"):
                        tneg = td.loc[td.y == 0, "s"].to_numpy()
                        if len(tneg):
                            row[f"auroc__{tier}"] = _auroc(
                                np.r_[np.ones(len(pos)), np.zeros(len(tneg))], np.r_[pos, tneg])
                if d["allele"].notna().any():
                    aucs = [a for _, ad in d.groupby("allele") if ad.y.nunique() == 2
                            for a in [_auroc(ad.y, ad.s)] if a is not None]
                    if aucs:
                        row["auroc_per_target_macro"] = float(np.mean(aucs))
                        row["n_targets"] = len(aucs)
                rows.append(row)
        out = pd.DataFrame(rows)
        return out.sort_values(["model", "auroc"], ascending=[True, False]) if len(out) else out


def _num(sub, col):
    return pd.to_numeric(sub[col], errors="coerce") if col in sub.columns \
        else pd.Series([np.nan] * len(sub), index=sub.index)


@dataset_metric
class Success(DatasetMetric):
    name = "success"
    description = "Per-model coverage, CAPRI acceptable/medium/high rates, median DockQ/iRMSD."

    def compute(self, table):
        pos = table[table["label"] == 1] if "label" in table else table
        rows = []
        for model, sub in pos.groupby("model"):
            dq = _num(sub, "dockq__dockq")
            row = {"model": model, "n_positives": len(sub),
                   "coverage": float(dq.notna().mean()),
                   "acceptable_rate": float((dq >= 0.23).mean()),
                   "medium_rate": float((dq >= 0.49).mean()),
                   "high_rate": float((dq >= 0.80).mean()),
                   "median_dockq": float(dq.median()) if dq.notna().any() else np.nan,
                   "mean_dockq": float(dq.mean()) if dq.notna().any() else np.nan}
            for label, col in (("median_irmsd", "dockq__irmsd"),
                               ("median_cdr_irmsd", "structural__cdr_irmsd"),
                               ("median_iface_f1", "interface__iface_f1")):
                v = _num(sub, col)
                if v.notna().any():
                    row[label] = float(v.median())
            rows.append(row)
        out = pd.DataFrame(rows)
        return out.sort_values("median_dockq", ascending=False) if len(out) else out
