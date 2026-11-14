# =============================================================================
#
# Evaluation pipeline: molecule property metrics.
#
# Pure-Python / RDKit molecular metrics that need NO GPU and NO Vina dependency.
# These are the standard SBDD (structure-based drug design) metrics used for the
# G2 gate and for the FGFR2 project's distinguishing metrics.
#
# All functions operate on RDKit Mol objects and/or SMILES strings and are
# unit-testable on any machine with RDKit installed (Windows, macOS, Linux).
#
# Metric conventions (consistent with the TargetDiff / DiffSBDD literature):
#   * validity      — fraction of generated molecules that are chemically valid
#                     (RDKit-sanitizable, parseable SMILES).
#   * uniqueness    — fraction of VALID molecules that are structurally distinct
#                     (unique canonical SMILES).
#   * novelty       — fraction of VALID molecules not present in the training /
#                     reference set (canonical SMILES not in the reference set).
#   * QED           — quantitative estimate of drug-likeness (0..1, higher better).
#   * SA            — synthetic accessibility score (1..10, LOWER is easier to
#                     synthesize). We use the Ertl & Schuffenhauer implementation
#                     (vendored sascorer.calculateScore), not the normalized
#                     (10-SA)/9 variant, so SA is directly comparable to the
#                     standard SBDD metric.
#   * diversity     — internal diversity of a set of molecules measured as the
#                     mean pairwise 1 - Tanimoto over Morgan fingerprints
#                     (1 = maximally diverse, 0 = all identical).
#
# Statistical red lines (see (internal) eval/README.md for the full contract):
#   * every headline number reported as mean ± std across >= 3 seeds;
#   * paired tests with p < 0.05 corrected by Bonferroni-Holm;
#   * this module only returns the per-seed numbers — the stats suite that
#     aggregates across seeds lives separately (see README).
# =============================================================================

from __future__ import annotations

import math
import os
from typing import Iterable, Optional, Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import QED
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

# ---------------------------------------------------------------------------
# SA scorer (synthetic accessibility)
# ---------------------------------------------------------------------------
# This repo vendors TargetDiff's SA implementation at
# baselines/targetdiff/utils/evaluation/sascorer.py. We reuse that exact code
# (calculateScore -> raw 1..10 SA) without modifying the vendored file.
# _SA_SCORER_PATH is resolved lazily so metrics.py can be imported even when the
# vendored tree is not present (e.g. a pure unit test on a machine without it);
# in that case SA functions raise a clear ImportError.
_SA_SCORER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "baselines", "targetdiff", "utils", "evaluation", "sascorer.py",
)

_sa_calculate_score = None  # lazy import of vendored sascorer.calculateScore


def _load_sa_scorer():
    """Lazily import the vendored SA scorer.

    Returns the raw `calculateScore(rdmol) -> float in [1, 10]` callable.
    Raises ImportError with clear instructions if the vendored file is absent.
    """
    global _sa_calculate_score
    if _sa_calculate_score is not None:
        return _sa_calculate_score
    if not os.path.exists(_SA_SCORER_PATH):
        raise ImportError(
            "SA scoring requires the vendored TargetDiff sascorer at:\n"
            f"  {_SA_SCORER_PATH}\n"
            "Please make sure the baselines/targetdiff tree is present "
            "(it is vendored in this repo and is NOT meant to be modified)."
        )
    import importlib.util

    spec = importlib.util.spec_from_file_location("_fgfr2_vendored_sascorer", _SA_SCORER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "calculateScore"):
        raise ImportError(f"{_SA_SCORER_PATH} does not expose calculateScore()")
    _sa_calculate_score = mod.calculateScore
    return _sa_calculate_score


# ---------------------------------------------------------------------------
# Input normalization helpers
# ---------------------------------------------------------------------------
def to_mol(molecule) -> Optional[Chem.Mol]:
    """Coerce a molecule input (RDKit Mol or SMILES string) to an RDKit Mol.

    Returns None if the input is not a valid molecule.
    """
    if molecule is None:
        return None
    if isinstance(molecule, Chem.Mol):
        return molecule
    if isinstance(molecule, str):
        m = Chem.MolFromSmiles(molecule)
        return m
    raise TypeError(
        f"Unsupported molecule type {type(molecule).__name__}; "
        "expected RDKit Mol or SMILES string"
    )


def canonical_smiles(molecule) -> Optional[str]:
    """Return the canonical isomeric SMILES of a molecule, or None if invalid."""
    m = to_mol(molecule)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(m)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------
def is_valid(molecule) -> bool:
    """True if the molecule is valid (RDKit-sanitizable)."""
    return to_mol(molecule) is not None


def validity(molecules: Sequence) -> float:
    """Fraction of molecules that are chemically valid (0..1).

    Invalid = unparseable SMILES or RDKit-sanitization failure.
    """
    if len(molecules) == 0:
        return float("nan")
    n_valid = sum(1 for m in molecules if is_valid(m))
    return n_valid / len(molecules)


# ---------------------------------------------------------------------------
# Uniqueness
# ---------------------------------------------------------------------------
def uniqueness(molecules: Sequence) -> float:
    """Fraction of VALID molecules that are unique (canonical SMILES distinct).

    Returns NaN if there are no valid molecules.
    """
    valid_smiles = [canonical_smiles(m) for m in molecules]
    valid_smiles = [s for s in valid_smiles if s is not None]
    if not valid_smiles:
        return float("nan")
    return len(set(valid_smiles)) / len(valid_smiles)


# ---------------------------------------------------------------------------
# Novelty
# ---------------------------------------------------------------------------
def novelty(molecules: Sequence, reference_set: Iterable) -> float:
    """Fraction of VALID molecules not present in the reference/training set.

    reference_set: an iterable of SMILES strings (the training/reference set).
    Comparison is on canonical isomeric SMILES.

    Returns NaN if there are no valid molecules.
    """
    ref = {canonical_smiles(s) for s in reference_set}
    ref.discard(None)
    valid_smiles = [canonical_smiles(m) for m in molecules]
    valid_smiles = [s for s in valid_smiles if s is not None]
    if not valid_smiles:
        return float("nan")
    n_novel = sum(1 for s in valid_smiles if s not in ref)
    return n_novel / len(valid_smiles)


# ---------------------------------------------------------------------------
# QED (quantitative estimate of drug-likeness)
# ---------------------------------------------------------------------------
def qed_score(molecule) -> float:
    """QED drug-likeness of a single molecule (0..1, higher is more drug-like).

    Returns NaN for invalid molecules.
    """
    m = to_mol(molecule)
    if m is None:
        return float("nan")
    try:
        return float(QED.qed(m))
    except Exception as e:
        print(f"[metrics] WARNING: SA scorer failed ({e}); returning NaN")
        return float("nan")


def qed_mean(molecules: Sequence) -> float:
    """Mean QED over VALID molecules. NaN if none are valid."""
    vals = [qed_score(m) for m in molecules]
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# SA (synthetic accessibility)
# ---------------------------------------------------------------------------
def sa_score(molecule) -> float:
    """Synthetic accessibility score (1..10) of a single molecule.

    LOWER is easier to synthesize (SA=1 trivial, SA=10 very hard).
    Uses the vendored Ertl & Schuffenhauer implementation.
    Returns NaN for invalid molecules.
    """
    m = to_mol(molecule)
    if m is None:
        return float("nan")
    try:
        calc = _load_sa_scorer()
        return float(calc(m))
    except Exception:
        return float("nan")


def sa_mean(molecules: Sequence) -> float:
    """Mean SA over VALID molecules. NaN if none are valid."""
    vals = [sa_score(m) for m in molecules]
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Diversity
# ---------------------------------------------------------------------------
def morgan_fingerprint(molecule, radius: int = 2, n_bits: int = 2048):
    """Morgan (ECFP-like) fingerprint for a molecule, or None if invalid.

    Uses the modern (non-deprecated) rdFingerprintGenerator API.
    """
    m = to_mol(molecule)
    if m is None:
        return None
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return generator.GetFingerprint(m)


def tanimoto_similarity(mol_a, mol_b, radius: int = 2, n_bits: int = 2048) -> float:
    """Tanimoto similarity between two molecules via Morgan fingerprints.

    Returns NaN if either molecule is invalid.
    """
    fp_a = morgan_fingerprint(mol_a, radius=radius, n_bits=n_bits)
    fp_b = morgan_fingerprint(mol_b, radius=radius, n_bits=n_bits)
    if fp_a is None or fp_b is None:
        return float("nan")
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def pairwise_tanimoto(molecules: Sequence, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Pairwise Tanimoto similarity matrix over *valid* molecules.

    Returns an (N_valid, N_valid) matrix with 1.0 on the diagonal.
    """
    fps = [morgan_fingerprint(m, radius=radius, n_bits=n_bits) for m in molecules]
    fps = [f for f in fps if f is not None]
    n = len(fps)
    sim = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            s = float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
            sim[i, j] = s
            sim[j, i] = s
    return sim


def internal_diversity(molecules: Sequence, radius: int = 2, n_bits: int = 2048) -> float:
    """Mean pairwise 1 - Tanimoto over a set of molecules.

    Also called "internal diversity" or "IntDiv" in the generative-chemistry
    literature. 1 = maximally diverse, 0 = all identical.
    Returns NaN if there are fewer than 2 valid molecules.
    """
    fps = [morgan_fingerprint(m, radius=radius, n_bits=n_bits) for m in molecules]
    fps = [f for f in fps if f is not None]
    n = len(fps)
    if n < 2:
        return float("nan")
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
            total += 1.0 - s
            count += 1
    return total / count


def diversity(molecules: Sequence, radius: int = 2, n_bits: int = 2048) -> float:
    """Alias of internal_diversity (mean pairwise 1 - Tanimoto)."""
    return internal_diversity(molecules, radius=radius, n_bits=n_bits)


# ---------------------------------------------------------------------------
# Aggregate metric report
# ---------------------------------------------------------------------------
def summarize_molecules(
    molecules: Sequence,
    reference_set: Optional[Iterable] = None,
    radius: int = 2,
    n_bits: int = 2048,
) -> dict:
    """Compute the standard SBDD metric bundle for a set of molecules.

    Returns a dict with keys:
        n_total, n_valid, validity, uniqueness, novelty (if reference_set given),
        qed_mean, sa_mean, internal_diversity.

    This is the per-set (per-seed) report. Statistical aggregation across seeds
    (mean±std, paired tests, Bonferroni-Holm) is handled separately — see
    (internal) eval/README.md.
    """
    n_total = len(molecules)
    valid = [m for m in molecules if is_valid(m)]
    report = {
        "n_total": n_total,
        "n_valid": len(valid),
        "validity": validity(molecules),
        "uniqueness": uniqueness(molecules),
        "qed_mean": qed_mean(molecules),
        "sa_mean": sa_mean(molecules),
        "internal_diversity": internal_diversity(molecules, radius=radius, n_bits=n_bits),
    }
    if reference_set is not None:
        report["novelty"] = novelty(molecules, reference_set)
    return report


# ---------------------------------------------------------------------------
# Convenience: metric over SMILES lists
# ---------------------------------------------------------------------------
def summarize_smiles(
    smiles_list: Sequence[str],
    reference_smiles: Optional[Sequence[str]] = None,
    radius: int = 2,
    n_bits: int = 2048,
) -> dict:
    """Like summarize_molecules but accepts a list of SMILES strings."""
    return summarize_molecules(smiles_list, reference_set=reference_smiles, radius=radius, n_bits=n_bits)


if __name__ == "__main__":
    import sys

    demo = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "c1ccccc1"]
    print("Demo metric report for:", demo)
    print(summarize_smiles(demo))
