#!/usr/bin/env python
"""Load & process a TCR-pMHC complex with kinapse — installed *remotely* from GitHub.

No local kinapse checkout needed: if `kinapse` is not importable this script
pip-installs it straight from the public repo, then annotates the complex
(TCR alpha/beta vs pMHC chains, IMGT numbering), and reports the interface and the
TCR-over-pMHC docking geometry.

    python load_tcr_pmhc.py 1AO7                 # fetch from RCSB by PDB id
    python load_tcr_pmhc.py path/to/complex.pdb  # or a local PDB
    python load_tcr_pmhc.py 1AO7 --json out.json

Works on Colab / any clean env. kinapse's `structures`/`geometry` extras pull
ANARCII (pip) for numbering, so no bioconda is required — but because kinapse's
loader *defaults* to legacy ANARCI, we pass ``legacy_anarci=False`` to force the
pip-installable ANARCII backend.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

#: pip-install spec for a clean environment (structures + geometry extras).
KINAPSE_SPEC = "kinapse[structures,geometry] @ git+https://github.com/LilianDenzler/kinapse.git"


def ensure_kinapse() -> None:
    """Import kinapse; if absent, pip-install it from GitHub (not a local checkout)."""
    try:
        import kinapse  # noqa: F401
        return
    except ImportError:
        print(f"kinapse not found — installing from GitHub:\n  {KINAPSE_SPEC}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", KINAPSE_SPEC])
        import kinapse  # noqa: F401
    print(f"kinapse {kinapse.__version__} ready")


def resolve_pdb(arg: str) -> str:
    """A local PDB path, or a 4-char PDB id downloaded from RCSB."""
    p = Path(arg)
    if p.exists():
        return str(p)
    if len(arg) == 4 and arg.isalnum():
        url = f"https://files.rcsb.org/download/{arg.upper()}.pdb"
        dst = Path(tempfile.gettempdir()) / f"{arg.upper()}.pdb"
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dst)
        return str(dst)
    raise FileNotFoundError(f"not a file and not a 4-char PDB id: {arg!r}")


def chain_sequences(pdb: str) -> dict:
    """{chain_id: one-letter sequence} of resolved protein residues (Biopython)."""
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1

    s = PDBParser(QUIET=True).get_structure("x", pdb)
    out = {}
    for ch in next(s.get_models()):
        aa = [r.resname for r in ch if r.id[0] == " "]
        if aa:
            out[ch.id] = "".join(seq1(r) for r in aa)
    return out


# mature beta-2 microglobulin (human, mouse) — highly conserved, so sequence
# similarity identifies b2m far more reliably than chain length (class-II MHC chains
# fall in the same length band but share no sequence with b2m).
_B2M_REFS = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM",
    "IQKTPQIQVYSRHPPENGKPNILNCYVTQFHPPHIEIQMLKNGKKIPKVEMSDMSFSKDWSFYILAHTEFTPTETDTYACRVKHASMAEPKTVYWDRDM",
)


def _is_b2m(seq: str) -> bool:
    import difflib
    return max(difflib.SequenceMatcher(None, seq, r).ratio() for r in _B2M_REFS) > 0.5


def label_chains(seqs: dict, alpha_id, beta_id, rec_set, lig_set) -> list:
    """Assign a role to every chain: tcr_alpha/tcr_beta/peptide/mhc/b2m/tcr/other.

    From kinapse (robust): TCR alpha/beta and the TCR-vs-pMHC split. Derived here:
    peptide = shortest ligand chain (<=30 aa); b2m = a ligand chain whose sequence
    matches conserved beta-2 microglobulin (difflib ratio > 0.5); every other ligand
    chain is MHC (class II has two MHC chains and no b2m).
    """
    lig_items = [(c, seqs[c]) for c in seqs if c in lig_set]
    pep_id = None
    if lig_items:
        cid, s = min(lig_items, key=lambda kv: len(kv[1]))
        if len(s) <= 30:
            pep_id = cid
    chains = []
    for cid, seq in seqs.items():
        if cid == alpha_id:
            role = "tcr_alpha"
        elif cid == beta_id:
            role = "tcr_beta"
        elif cid in rec_set:
            role = "tcr"                      # extra/unpaired TCR chain
        elif cid == pep_id:
            role = "peptide"
        elif cid in lig_set and _is_b2m(seq):
            role = "b2m"
        elif cid in lig_set:
            role = "mhc"
        else:
            role = "other"
        chains.append({"chain_id": cid, "role": role, "length": len(seq), "sequence": seq})
    return chains


def load_and_process(pdb: str) -> dict:
    """Annotate + describe a TCR-pMHC complex. Returns a JSON-able summary dict,
    including per-chain sequences and a grouped ``cofolding_inputs`` block ready to
    feed a co-folding model (AF3 / Boltz / Chai / tFold)."""
    from kinapse.structures import TCRpMHC
    from kinapse.scoring import infer_tcr_pmhc_chains

    # force ANARCII (pip) rather than the legacy bioconda ANARCI default
    cx = TCRpMHC(input_pdb=pdb, tcr_kwargs={"legacy_anarci": False})

    pairs = [{"alpha_chain": p.alpha_chain_id, "beta_chain": p.beta_chain_id,
              "alpha_type": p.alpha_type, "beta_type": p.beta_type} for p in cx.tcr.pairs]
    rec, lig = infer_tcr_pmhc_chains(pdb, legacy_anarci=False)

    # per-chain sequences + roles (co-folding input)
    seqs = chain_sequences(pdb)
    alpha_id = cx.tcr.pairs[0].alpha_chain_id if cx.tcr.pairs else None
    beta_id = cx.tcr.pairs[0].beta_chain_id if cx.tcr.pairs else None
    chains = label_chains(seqs, alpha_id, beta_id, set(rec), set(lig))

    def _seqs_of(role):
        return [c["sequence"] for c in chains if c["role"] == role]

    cofolding_inputs = {
        "tcr_alpha": next(iter(_seqs_of("tcr_alpha")), None),
        "tcr_beta": next(iter(_seqs_of("tcr_beta")), None),
        "peptide": next(iter(_seqs_of("peptide")), None),
        "mhc": _seqs_of("mhc"),     # list (class II has two chains)
        "b2m": next(iter(_seqs_of("b2m")), None),
    }

    iface = cx.interface(cutoff=5.0, with_bsa=True)
    interface = {"receptor_chains": list(iface.rec_chains), "ligand_chains": list(iface.lig_chains),
                 "n_atom_contacts": iface.n_atom_contacts, "bsa_A2": iface.bsa,
                 "n_interface_residues": iface.n_interface_residues}

    geometry = None
    try:
        g = cx.docking_geometry()
        keys = ["incident_angle", "tilt_alpha_mhc", "tilt_beta_mhc",
                "theta_rA", "phi_rA", "theta_rB", "phi_rB",
                "d_alpha_mhc", "d_beta_mhc", "alpha_cdr3_bend_deg", "beta_cdr3_bend_deg"]
        geometry = {k: g.get(k) for k in keys}
    except Exception as exc:  # noqa: BLE001
        geometry = {"error": str(exc)}

    return {"pdb": pdb, "tcr_pairs": pairs, "receptor_chains": rec, "ligand_chains": lig,
            "chains": chains, "cofolding_inputs": cofolding_inputs,
            "interface": interface, "docking_geometry": geometry}


def _print(summary: dict) -> None:
    print("\n==================== TCR-pMHC summary ====================")
    print(f"structure: {summary['pdb']}")
    for i, p in enumerate(summary["tcr_pairs"]):
        print(f"  TCR pair {i}: alpha={p['alpha_chain']}({p['alpha_type']})  "
              f"beta={p['beta_chain']}({p['beta_type']})")
    print(f"  receptor (TCR) chains : {summary['receptor_chains']}")
    print(f"  ligand (pMHC) chains  : {summary['ligand_chains']}")
    print("  chains / sequences (co-folding input):")
    for c in summary["chains"]:
        s = c["sequence"]
        disp = s if len(s) <= 50 else s[:47] + "..."
        print(f"    {c['chain_id']}  [{c['role']:<9}] {c['length']:>4} aa  {disp}")
    it = summary["interface"]
    print(f"  interface: {it['n_interface_residues']} residues, "
          f"{it['n_atom_contacts']} atom contacts, BSA={it['bsa_A2']} A^2")
    g = summary["docking_geometry"]
    if "error" in g:
        print(f"  docking geometry: ERROR {g['error']}")
    else:
        print(f"  docking geometry: incident_angle={g['incident_angle']:.1f}deg  "
              f"tilt_alpha={g['tilt_alpha_mhc']:.1f}  tilt_beta={g['tilt_beta_mhc']:.1f}")
        print(f"                    CDR3 bend alpha={g['alpha_cdr3_bend_deg']:.1f}  "
              f"beta={g['beta_cdr3_bend_deg']:.1f}")
    print("=========================================================\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structure", help="a 4-char PDB id (fetched from RCSB) or a local .pdb path")
    ap.add_argument("--json", default=None, help="also write the summary to this JSON file")
    a = ap.parse_args(argv)

    ensure_kinapse()
    pdb = resolve_pdb(a.structure)
    summary = load_and_process(pdb)
    _print(summary)
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=2))
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
