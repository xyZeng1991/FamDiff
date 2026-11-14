# =============================================================================
#
# FamDiff evaluation pipeline (P1 milestone).
#
# Wrapper around the PoseBusters conformational-validity checker.
#
# PoseBusters (Buttenschoen et al., 2024, https://github.com/maabuu/posebusters)
# checks a molecule/pose against a battery of chemically sensible rules
# (bond lengths, bond angles, internal clashes, aromatic ring flatness, etc.).
#
# Behaviour contract:
#   * If `posebusters` is installed, `check_molecules()` runs the full checks
#     and returns a per-molecule pass/fail dict.
#   * If `posebusters` is NOT installed, the module raises a clear ImportError
#     with install instructions — it does NOT silently pass. (Silently passing
#     would hide a missing dependency and give a falsely green gate.)
#   * `sanitization_validity()` is a pure-RDKit fallback that only verifies the
#     molecule is RDKit-sanitizable (a much weaker check than PoseBusters, but
#     useful as a smoke test or when PoseBusters is unavailable).
#
# NOTE: PoseBusters requires a 3D pose (conformer) to evaluate conformational
# validity. Pass molecules WITH an embedded conformer. If a molecule has no 3D
# conformer, that molecule is reported as a failure with reason 'no_conformer'.
# =============================================================================

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from rdkit import Chem

# ---------------------------------------------------------------------------
# Optional PoseBusters import
# ---------------------------------------------------------------------------
try:  # pragma: no cover - depends on environment
    import posebusters  # noqa: F401
    from posebusters import PoseBusters
    _HAS_POSEBUSTERS = True
except Exception as exc:  # ImportError or any runtime import failure
    _HAS_POSEBUSTERS = False
    _POSEBUSTERS_IMPORT_ERROR = exc


def posebusters_available() -> bool:
    """True if the PoseBusters package is importable."""
    return _HAS_POSEBUSTERS


def _require_posebusters():
    """Raise a clear ImportError if PoseBusters is not installed."""
    if not _HAS_POSEBUSTERS:
        raise ImportError(
            "PoseBusters is required for conformational-validity checking but is "
            "not installed (import failed).\n"
            "Install it with one of:\n"
            "  pip install posebusters\n"
            "  conda install -c conda-forge posebusters\n"
            "This module will NOT silently skip the PoseBusters check — a missing "
            "dependency must be surfaced, not hidden.\n"
            "If you only need the weak RDKit-sanitization validity check, use "
            "eval.posebusters_check.sanitization_validity() instead.\n"
            f"Underlying import error: {_POSEBUSTERS_IMPORT_ERROR}"
        )


# ---------------------------------------------------------------------------
# Pure-RDKit fallback: sanitization validity
# ---------------------------------------------------------------------------
def _to_mol(molecule) -> Optional[Chem.Mol]:
    """Coerce an RDKit Mol or SMILES string to a sanitized RDKit Mol, else None."""
    if molecule is None:
        return None
    if isinstance(molecule, Chem.Mol):
        try:
            Chem.SanitizeMol(molecule)
            return molecule
        except Exception:
            return None
    if isinstance(molecule, str):
        m = Chem.MolFromSmiles(molecule)
        return m
    raise TypeError(
        f"Unsupported molecule type {type(molecule).__name__}; "
        "expected RDKit Mol or SMILES string"
    )


def sanitization_validity(molecule) -> bool:
    """Pure-RDKit validity: is the molecule RDKit-sanitizable?

    This is a WEAK check (only structural sanitization, no 3D/pose rules).
    Prefer check_molecules() when PoseBusters is available.
    """
    return _to_mol(molecule) is not None


def sanitization_validity_batch(molecules: Sequence) -> List[bool]:
    """Batch pure-RDKit sanitization validity (weak check)."""
    return [sanitization_validity(m) for m in molecules]


# ---------------------------------------------------------------------------
# PoseBusters check_molecules
# ---------------------------------------------------------------------------
def check_molecules(
    molecules: Sequence,
    full_report: bool = False,
    top_n: Optional[int] = None,
) -> Dict[str, dict]:
    """Run PoseBusters conformational-validity checks on a set of molecules.

    Parameters
    ----------
    molecules : sequence of RDKit Mol or SMILES strings.
        Molecules to check. PoseBusters needs a 3D conformer; SMILES-only inputs
        (no conformer) are reported as failures with reason 'no_conformer'.
    full_report : bool
        If True, return PoseBusters' full per-check report (all sub-checks).
        If False (default), return a compact per-molecule pass/fail dict.
    top_n : int, optional
        If set, only check the first `top_n` molecules.

    Returns
    -------
    dict keyed by molecule index (0-based integer) -> value dict:
        {'pass': bool, 'reason': str}
        or, when full_report=True, the full PoseBusters result dict for the
        molecule (which itself contains 'results' and 'passed').

    Raises
    ------
    ImportError
        If PoseBusters is not installed.
    """
    _require_posebusters()

    mols = list(molecules)
    if top_n is not None:
        mols = mols[:top_n]

    out: Dict[str, dict] = {}
    pb = PoseBusters(config="dock")  # 'dock' config = all conformational-validity checks

    for idx, m in enumerate(mols):
        rdmol = _to_mol(m)
        if rdmol is None:
            out[str(idx)] = {"pass": False, "reason": "unparseable_or_sanitization_failed"}
            continue
        if rdmol.GetNumConformers() == 0:
            out[str(idx)] = {"pass": False, "reason": "no_conformer"}
            continue

        try:
            result = pb.molcheck(rdmol)
            if full_report:
                # result is a dict with 'results' (per-check) and 'passed' (bool)
                out[str(idx)] = {
                    "pass": bool(result.get("passed", False)),
                    "reason": "" if result.get("passed", False) else "posebusters_failed",
                    "full_report": result,
                }
            else:
                passed = bool(result.get("passed", False))
                out[str(idx)] = {
                    "pass": passed,
                    "reason": "ok" if passed else "posebusters_failed",
                }
        except Exception as exc:
            out[str(idx)] = {"pass": False, "reason": f"posebusters_error: {exc}"}

    return out


def validity_rate(molecules: Sequence, top_n: Optional[int] = None) -> float:
    """Fraction of molecules passing PoseBusters conformational-validity checks.

    Raises ImportError if PoseBusters is not installed.
    """
    res = check_molecules(molecules, full_report=False, top_n=top_n)
    if not res:
        return float("nan")
    return sum(1 for v in res.values() if v["pass"]) / len(res)


if __name__ == "__main__":
    print("posebusters_available:", posebusters_available())
    if posebusters_available():
        demo = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
        print(check_molecules(demo))
    else:
        print("PoseBusters not installed; pure-RDKit fallback available only.")
        print("sanitization_validity('aspirin') =",
              sanitization_validity("CC(=O)Oc1ccccc1C(=O)O"))
