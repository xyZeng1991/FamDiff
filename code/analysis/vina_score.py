# =============================================================================
#
# FamDiff evaluation pipeline (P1 milestone).
#
# Clean wrapper around the vendored TargetDiff docking code:
#   baselines/targetdiff/utils/evaluation/docking_vina.py   (VinaDockingTask)
#   baselines/targetdiff/utils/evaluation/docking_qvina.py  (QVinaDockingTask)
#
# We REUSE the vendored engines verbatim — we do NOT rewrite the docking
# machinery. This module only exposes a clean, uniform interface:
#
#       vina_score(mol, protein_root, mode='score_only'|'minimize'|'dock')
#
# and a family-analogue for QVina:
#
#       qvina_score(mol, protein_root)
#
# IMPORTANT (environment):
#   * Vina docking requires the full TargetDiff docking stack:
#       openbabel / pybel, meeko, vina, AutoDockTools, pdb2pqr30, numpy.
#     These live in the supercomputer's `dock` conda env (conda-pack
#     ~/run/envs/dock.tar.gz). They are generally NOT available in the local
#     Windows dev environment — that is EXPECTED. This module imports the
#     vendored code lazily, so importing eval.vina_score itself never fails;
#     only calling vina_score() raises a clear error if the stack is missing.
#   * `protein_root` must point at a directory whose layout matches TargetDiff's
#     CrossDocked convention: <pocket_dir>/<PDBId>_<chain>_<pocket>.sdf and
#     <PDBId>_<chain>_rec.pdb. For FGFR2-family panel docking the caller should
#     point protein_root at a directory holding the holo receptor PDBs (see
#     selectivity_panel.py).
#
# This module is a thin interface; the actual docking runs on the supercomputer.
# =============================================================================

from __future__ import annotations

import os
from typing import List, Optional, Union

from rdkit import Chem

# ---------------------------------------------------------------------------
# Locate the vendored TargetDiff evaluation package
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EVAL_DIR = os.path.join(
    _ROOT, "baselines", "targetdiff", "utils", "evaluation"
)
_VINA_PATH = os.path.join(_EVAL_DIR, "docking_vina.py")
_QVINA_PATH = os.path.join(_EVAL_DIR, "docking_qvina.py")

# Lazy-loaded module references (set on first use)
_VinaDockingTask = None
_QVinaDockingTask = None
_dock_import_error = None


def _check_vendored_files():
    """Verify the vendored targetdiff evaluation files exist."""
    missing = [p for p in (_VINA_PATH, _QVINA_PATH) if not os.path.exists(p)]
    if missing:
        raise ImportError(
            "Vendored TargetDiff docking code not found. Missing:\n"
            + "\n".join(f"  {p}" for p in missing)
            + "\nPlease make sure baselines/targetdiff is present (vendored, "
            "not to be modified)."
        )


def _load_docking_stack():
    """Lazily import the vendored docking tasks and their dependencies.

    Raises ImportError (with install guidance) if the docking stack is missing.
    """
    global _VinaDockingTask, _QVinaDockingTask, _dock_import_error
    if _VinaDockingTask is not None:
        return _VinaDockingTask, _QVinaDockingTask

    _check_vendored_files()

    # Validate the heavy third-party dependencies up front so we surface a
    # clear message rather than a confusing traceback.
    missing_deps = []
    for modname, hint in [
        ("openbabel", "pip install openbabel-wheel / conda install -c conda-forge openbabel"),
        ("meeko", "pip install meeko"),
        ("vina", "pip install vina"),
        ("AutoDockTools", "conda install -c conda-forge autodocktools"),
    ]:
        try:
            __import__(modname)
        except Exception:
            missing_deps.append(f"{modname}  ({hint})")

    if missing_deps:
        _dock_import_error = (
            "The Vina docking stack is not fully installed. Missing:\n"
            + "\n".join("  - " + d for d in missing_deps)
            + "\nThis is expected on the local dev machine. Run docking on the "
            "supercomputer in the 'dock' conda env "
            "(conda-pack ~/run/envs/dock.tar.gz)."
        )
        raise ImportError(_dock_import_error)

    try:
        import importlib.util

        spec_v = importlib.util.spec_from_file_location("_fgfr2_docking_vina", _VINA_PATH)
        mod_v = importlib.util.module_from_spec(spec_v)
        spec_v.loader.exec_module(mod_v)
        _VinaDockingTask = mod_v.VinaDockingTask

        spec_q = importlib.util.spec_from_file_location("_fgfr2_docking_qvina", _QVINA_PATH)
        mod_q = importlib.util.module_from_spec(spec_q)
        spec_q.loader.exec_module(mod_q)
        _QVinaDockingTask = mod_q.QVinaDockingTask
    except Exception as exc:
        _dock_import_error = f"Failed to import vendored docking code: {exc}"
        raise ImportError(_dock_import_error)

    return _VinaDockingTask, _QVinaDockingTask


# ---------------------------------------------------------------------------
# Public interface: Vina
# ---------------------------------------------------------------------------
def vina_score(
    mol: Chem.Mol,
    protein_root: str,
    ligand_filename: Optional[str] = None,
    mode: str = "dock",
    exhaustiveness: int = 8,
    tmp_dir: str = "./tmp_vina",
    buffer: float = 5.0,
    size_factor: float = 1.0,
    center: Optional[List[float]] = None,
    seed: int = 0,
) -> float:
    """Run Vina on a ligand against a receptor and return the best affinity.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        The ligand molecule (with a 3D conformer).
    protein_root : str
        Root directory of receptor PDBs (TargetDiff CrossDocked layout, or a
        directory holding the FGFR2-family holo PDBs for selectivity panel runs).
    ligand_filename : str, optional
        The ligand's CrossDocked-style filename used to locate the matching
        receptor PDB (e.g. '<pocket>/<PDBId>_<chain>_<pocket>.sdf'). If None,
        the VinaDockingTask.from_generated_mol path is used, which requires the
        filename to derive the receptor PDB. For arbitrary ligands (FGFR2 panel)
        pass the receptor explicitly via protein_root + a provided filename, or
        construct the task directly.
    mode : str
        'score_only' (no pose generation), 'minimize' (local minimization), or
        'dock' (full docking; default). Lower (more negative) = stronger binding.
    exhaustiveness : int
        Vina exhaustiveness for 'dock' mode.
    tmp_dir : str
        Scratch directory for PDBQT/SDF intermediates.
    buffer, size_factor, center : box-definition controls forwarded to the task.
    seed : int
        Vina random seed (0 = random).

    Returns
    -------
    float
        Best Vina affinity (kcal/mol). Lower is better.

    Raises
    ------
    ImportError
        If the docking stack is unavailable.
    """
    VinaTask, _ = _load_docking_stack()

    if ligand_filename is not None:
        # Reuse the vendored from_generated_mol path, which derives the receptor
        # PDB from the ligand filename under protein_root.
        task = VinaTask.from_generated_mol(
            mol, ligand_filename, protein_root=protein_root,
            tmp_dir=tmp_dir, center=center, size_factor=size_factor, buffer=buffer,
        )
    else:
        # Caller must give us the receptor path via a constructed task. We build
        # a task directly; receptor_path is required. Since from_generated_mol
        # needs a filename, for arbitrary panel ligands we require the caller to
        # pass ligand_filename that maps to a receptor PDB under protein_root.
        raise ValueError(
            "ligand_filename is required: vina_score uses the TargetDiff "
            "convention of deriving the receptor PDB from the ligand filename "
            "under protein_root. For FGFR2-family panel docking, pass a "
            "ligand_filename whose basename[:10] (PDBId_Chain) matches the "
            "receptor PDB present in protein_root."
        )

    results = task.run(mode=mode, exhaustiveness=exhaustiveness, seed=seed)
    if not results or "affinity" not in results[0]:
        raise RuntimeError("Vina docking returned no affinity result.")
    return float(results[0]["affinity"])


# ---------------------------------------------------------------------------
# Public interface: QVina
# ---------------------------------------------------------------------------
def qvina_score(
    mol: Chem.Mol,
    protein_root: str,
    ligand_filename: Optional[str] = None,
    exhaustiveness: int = 16,
    tmp_dir: str = "./tmp_qvina",
    conda_env: str = "adt",
    size_factor: float = 1.0,
    center: Optional[List[float]] = None,
    use_uff: bool = True,
) -> float:
    """Run QVina2 on a ligand and return the best affinity (kcal/mol).

    QVina2 is the fast variant used for large-scale screening. Lower = stronger.
    See vina_score() for parameter semantics.
    """
    _, QVinaTask = _load_docking_stack()
    if ligand_filename is None:
        raise ValueError(
            "ligand_filename is required to derive the receptor PDB under "
            "protein_root (TargetDiff convention)."
        )
    task = QVinaTask.from_generated_mol(
        mol, ligand_filename, protein_root=protein_root,
        conda_env=conda_env, tmp_dir=tmp_dir, use_uff=use_uff,
        center=center, size_factor=size_factor,
    )
    results = task.run_sync()
    if not results or "affinity" not in results[0]:
        raise RuntimeError("QVina docking returned no affinity result.")
    return float(results[0]["affinity"])


# ---------------------------------------------------------------------------
# Convenience: batch scoring
# ---------------------------------------------------------------------------
def batch_vina_scores(
    mols: List[Chem.Mol],
    protein_root: str,
    ligand_filename: Optional[str] = None,
    mode: str = "dock",
    exhaustiveness: int = 8,
    tmp_dir: str = "./tmp_vina",
    buffer: float = 5.0,
    size_factor: float = 1.0,
    seed: int = 0,
) -> List[float]:
    """Run vina_score for a list of molecules; returns a list of affinities."""
    return [
        vina_score(
            m, protein_root, ligand_filename=ligand_filename, mode=mode,
            exhaustiveness=exhaustiveness, tmp_dir=tmp_dir, buffer=buffer,
            size_factor=size_factor, seed=seed,
        )
        for m in mols
    ]


if __name__ == "__main__":
    print("eval.vina_score imported OK.")
    print("Vendored files present:",
          os.path.exists(_VINA_PATH), os.path.exists(_QVINA_PATH))
    try:
        _load_docking_stack()
        print("Docking stack: available.")
    except ImportError as e:
        print("Docking stack: NOT available locally (expected).")
        print(str(e).splitlines()[0])
