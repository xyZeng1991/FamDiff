# Baseline reproduction and adaptation code

This directory holds the five-baseline comparison line of the manuscript
(SI Table S2). It contains the adaptation scripts, cluster job definitions,
and per-line evaluation harness used to produce the benchmark; model weights
and raw generated libraries are data artifacts and are not bundled (see the
repository README for the data layout).

## Layout

| Directory | Line (SI Table S2) | Content |
|---|---|---|
| `targetdiff/` | TargetDiff | The PyTorch 2.x re-implementation of the released protocol used as the FamDiff backbone and TargetDiff baseline (full checkout: `models/`, `datasets/`, `utils/`, `scripts/`, `configs/`; adaptation notes in `DATA_PIPELINE_PLAN.md`, `TORCH2_ADAPTATION_PLAN.md`) |
| `targetdiff_patches/` | TargetDiff | Patched `train_diffusion.py` (resume support) plus the resume-mode job script and patch README |
| `data_pipeline/` | TargetDiff | Shared CrossDocked data preparation on the compute cluster: environment checks, download, PDB fetch, pocket extraction, leakage and kinome-coverage checks, and the generic train/sample/dock job templates |
| `diffsbdd/` | DiffSBDD | CrossDocked year-subset shards (2021/2022/2023) following the original data split: lmdb-to-npz converter + tests, env build, extract and shard-smoke job scripts |
| `molcraft/` | MolCRAFT | Released-checkpoint, one-epoch evaluation library: env build, smoke/train jobs, `generated.pt` verification and deterministic 30-pocket x 100-molecule subset extraction (`mc_pt_extract.py`, `mc_extract_r2.sbatch`) |
| `flowr/` | FLOWR | One-training-epoch adaptation: lmdb-to-smiles converter patch (`FLOWR_lmdb2smol.py`), train and smoke job scripts |
| `pocket2mol/` | Pocket2Mol | 10k-iteration adaptation (official scale 300k), initialization pool disabled, protein-atom cap 3500 (`P2MOL_MAX_PROT_ATOMS`), array-sharded sampling with checkpoint verification |
| `panel/` | all five lines | Four-receptor selectivity-panel harness (P1c): baseline SDF docking (`baseline_sel_dock.py`), aggregation into the main-table feed (`baseline_sel_summary.py`, `main_table_v1.py`), molecule-level validity gate (`ligand_validity.py`), armC top-30 ranking (`select_top30.py`), and the corresponding cluster job scripts |

## Notes

- Job scripts (`.sbatch`/`.sh`) reference the Slurm cluster layout used for
  the runs: `/data/home/$USER/run/{data,vendor,logs}`. Replace `$USER`-rooted
  paths with your own cluster layout before use; partition names are the
  cluster's GPU queue names (edit for your cluster).
- The vendored TargetDiff tree expects the official CrossDocked lmdb under
  the data root documented in `targetdiff/DATA_PIPELINE_PLAN.md`.
- Per-line counts, docking filters, and scope restrictions (e.g. DiffSBDD
  docking-error rows, Pocket2Mol invalid-slot backfill) are registered in the
  pre-registrations and reproduced in the SI; the aggregation scripts apply
  them verbatim.
