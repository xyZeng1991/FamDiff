# =============================================================================
#
# FamDiff evaluation pipeline (P1 milestone).
#
# FGFR family-selectivity analysis STUB.
#
# The FGFR2 project's distinguishing metric is FAMILY SELECTIVITY: a good
# candidate should bind the FGFR2 pocket strongly while binding the closely
# related FGFR1/3/4 isoforms more weakly. FGFR1/2/3/4 share high sequence
# identity in the ATP pocket, so selectivity is the key differentiator over
# pan-FGFR inhibitors.
#
# This file defines the INTERFACE (function signatures + docstrings) only.
# The actual docking runs on the supercomputer (Vina against each holo pocket),
# so this module must be importable locally with no docking stack. All heavy
# work is deferred to the supercomputer via eval.vina_score.
#
# Holo structures used for the selectivity panel (per project plan):
#   FGFR2 (target):  8SWE, 2PSQ, 8STG   (holo, ATP-competitive inhibitors)
#   FGFR1 (off-target): 5EW8, 4V04, 3RHX
#   FGFR3 (off-target): 4K33
#   FGFR4 (off-target): 4QQT, 6V9C
#
# Selectivity ratio convention: for a molecule m,
#     selectivity_FGFR2_over_X(m) = -Vina(m, FGFR2) / -Vina(m, FGFRX)
#   = Vina(m, FGFR2) / Vina(m, FGFRX)   (both affinities are negative kcal/mol;
#     a value > 1 means FGFR2 is bound more strongly than isoform X).
#
# Statistical red lines apply (see the repository README): report mean±std across >=3
# seeds, paired tests p<0.05 with Bonferroni-Holm correction.
# =============================================================================

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

# FGFR holo PDB structures used for the selectivity panel.
FGFR_HOLO_STRUCTURES: Dict[str, List[str]] = {
    "FGFR2": ["8SWE", "2PSQ", "8STG"],
    "FGFR1": ["5EW8", "4V04", "3RHX"],
    "FGFR3": ["4K33"],
    "FGFR4": ["4QQT", "6V9C"],
}

# Convenience: every PDB id in the panel.
ALL_PANEL_PDB = sorted(
    {pdb for pdbs in FGFR_HOLO_STRUCTURES.values() for pdb in pdbs}
)


def panel_target(isoform: str = "FGFR2") -> List[str]:
    """Return the holo PDB ids for a given FGFR isoform."""
    if isoform not in FGFR_HOLO_STRUCTURES:
        raise KeyError(
            f"Unknown isoform '{isoform}'. Known: {list(FGFR_HOLO_STRUCTURES)}"
        )
    return FGFR_HOLO_STRUCTURES[isoform]


def dock_molecule_against_panel(
    mol,
    protein_root: str,
    ligand_filename: str,
    mode: str = "dock",
    exhaustiveness: int = 8,
    tmp_dir: str = "./tmp_panel",
    use_qvina: bool = False,
) -> Dict[str, float]:
    """STUB — dock one molecule against every FGFR holo pocket.

    Interface contract (implemented on the supercomputer):
      1. For each PDB id in ALL_PANEL_PDB, locate its receptor PDB under
         protein_root and run eval.vina_score.vina_score (or qvina_score if
         use_qvina=True) to obtain a Vina affinity.
      2. Return a dict {pdb_id: affinity_kcal_mol} for every pocket.

    Returns
    -------
    dict mapping PDB id -> Vina affinity (kcal/mol, more negative = stronger).

    Raises
    ------
    NotImplementedError
        Always, on the local dev machine. This is a stub; the real docking runs
        on the supercomputer in the 'dock' env.
    """
    raise NotImplementedError(
        "selectivity_panel.dock_molecule_against_panel is a STUB. "
        "The real implementation runs on the supercomputer in the 'dock' conda "
        "env. It will iterate over ALL_PANEL_PDB, call eval.vina_score for each "
        "holo pocket, and return {pdb_id: affinity}."
    )


def compute_selectivity_ratios(
    affinity_by_pdb: Dict[str, float],
    target_isoform: str = "FGFR2",
) -> Dict[str, float]:
    """Compute FGFR-family selectivity ratios from per-pocket affinities.

    Parameters
    ----------
    affinity_by_pdb : dict
        {pdb_id: vina_affinity_kcal_mol} for the panel pockets (from
        dock_molecule_against_panel).
    target_isoform : str
        The isoform whose pocket is the selectivity target (default 'FGFR2').

    Returns
    -------
    dict {isoform: selectivity_ratio}
        selectivity_ratio for isoform X =
            -affinity(target pocket) / -affinity(X pocket)
        i.e. Vina(target)/Vina(X). Values > 1 indicate the molecule prefers the
        target pocket over isoform X. Ratios are averaged over the multiple holo
        structures per isoform when available.

    This is a pure numeric helper (no docking), so it runs locally.
    """
    target_pdbs = panel_target(target_isoform)
    target_aff = [
        affinity_by_pdb[p] for p in target_pdbs if p in affinity_by_pdb
    ]
    if not target_aff:
        raise ValueError(
            f"No affinities found for target isoform {target_isoform} "
            f"(needs at least one of {target_pdbs})."
        )
    target_mean = sum(target_aff) / len(target_aff)
    if target_mean >= 0:
        # A non-negative "affinity" is not a real binding score; guard anyway.
        raise ValueError(
            f"Target pocket mean affinity is non-negative ({target_mean:.3f} "
            "kcal/mol); affinities must be negative (binding energies)."
        )

    ratios: Dict[str, float] = {}
    for isoform, pdbs in FGFR_HOLO_STRUCTURES.items():
        if isoform == target_isoform:
            ratios[isoform] = 1.0  # self-selectivity = 1 by definition
            continue
        aff = [affinity_by_pdb[p] for p in pdbs if p in affinity_by_pdb]
        if not aff:
            ratios[isoform] = float("nan")
            continue
        isoform_mean = sum(aff) / len(aff)
        if isoform_mean >= 0:
            ratios[isoform] = float("nan")
            continue
        ratios[isoform] = target_mean / isoform_mean
    return ratios


def summarize_selectivity(
    molecules: Sequence,
    protein_root: str,
    ligand_filename: str,
    mode: str = "dock",
    exhaustiveness: int = 8,
    use_qvina: bool = False,
    tmp_dir: str = "./tmp_panel",
) -> Dict[str, dict]:
    """STUB — run the full selectivity panel over a set of molecules.

    This is the entry point the eval pipeline calls on the supercomputer. It:
      1. For each molecule, docks against every FGFR holo pocket.
      2. Computes selectivity ratios per molecule.
      3. Returns a per-molecule summary plus a mean±std panel summary across
         molecules (single seed). Cross-seed aggregation is handled by the
         stats suite (see the repository README).

    Raises
    ------
    NotImplementedError
        Always, locally. Supercomputer implementation only.
    """
    raise NotImplementedError(
        "selectivity_panel.summarize_selectivity is a STUB. "
        "Supercomputer implementation only (in the 'dock' env)."
    )


if __name__ == "__main__":
    print("FGFR selectivity panel stub imported OK.")
    print("Panel:", FGFR_HOLO_STRUCTURES)
    print("All PDB:", ALL_PANEL_PDB)
    # Pure-numeric helper works locally:
    demo_aff = {"8SWE": -9.5, "2PSQ": -9.2, "8STG": -9.0,
                "5EW8": -8.1, "4V04": -8.0, "3RHX": -8.3,
                "4K33": -7.6, "4QQT": -7.0, "6V9C": -7.2}
    print("Demo selectivity ratios:", compute_selectivity_ratios(demo_aff))
