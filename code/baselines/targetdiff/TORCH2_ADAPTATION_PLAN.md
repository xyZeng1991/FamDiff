# TargetDiff → PyTorch 2.7 / PyG 2.8 Adaptation Plan

**Project:** FamDiff baseline port, P1 milestone — reproduce TargetDiff on `torch≥2.7 + CUDA12.8`
**Vendored repo:** official TargetDiff (ICLR 2023), env pinned to `python3.8 + torch1.13.1 + PyG2.2.0 + torch-scatter2.1.0 + cuda11.6`
**Target env (supercomputer):** `python≥3.10 + torch2.7.0+cu128 + PyG2.8 + torch_scatter/torch_sparse (cu128 wheels)`

This is a **read-only static analysis**. No source files were modified and no GPU code was run.

---

## Conclusion

The vendored TargetDiff code is **mostly torch2.x-safe**. The model forward/loss/sampling math is written with
`torch_scatter` ops and hand-written EGNN layers (no PyG `EGNN` class, no PyG `MessagePassing`), so it does **not**
depend on removed PyG layer classes. The torch_scatter ops used (`scatter_sum`, `scatter_mean`, `scatter_softmax`,
`scatter_add`, `scatter`, `segment_coo`) are all still present in current `torch_scatter` wheels, so as long as the
cu128 `torch_scatter`/`torch_sparse` wheels are installed the core compute runs.

The genuinely **hard breakages** are concentrated in **data loading / checkpoint loading**, not in the NN math:

1. **`torch.load` default `weights_only=True` (torch 2.6+)** breaks the dataset **split** file load in
   `datasets/__init__.py` — this is on the **training path** and will hard-fail at startup.
2. **`np.bool` removed (numpy 1.24+)** in `utils/data.py` — breaks data **preprocessing** (`PocketLigandPairDataset._process`).
3. **PyG 2.8 swapped `torch-cluster` → `pyg-lib`** for `knn_graph`/`radius_graph` — a dependency change, not a code change; the `flow=`/`k=` calls still work, but the env must install `pyg-lib==0.7.0` (or keep `torch-cluster`).
4. **`rdkit.six` removed (rdkit ≥2023.09)** breaks `utils/evaluation/sascorer.py` — eval path only.
5. **Latent `self.r` undefined** in `models/uni_transformer.py` radius branch — only hit if `cutoff_mode='radius'` (default config uses `knn`, so not hit by default, but a real landmine).

Everything else is deprecation-warning level (non-breaking) or off the core train/sample path.

---

## Key Paths

| Path (absolute) | Role |
|---|---|
| `...\targetdiff\scripts\train_diffusion.py` | **Core training** entry point |
| `...\targetdiff\scripts\sample_diffusion.py` | **Core sampling** entry point |
| `...\targetdiff\models\molopt_score_model.py` | ScorePosNet3D model + diffusion math (core) |
| `...\targetdiff\models\uni_transformer.py` | UniTransformerO2 backbone (core, default `model_type: uni_o2`) |
| `...\targetdiff\models\egnn.py` | Hand-written EGNN (used when `model_type: egnn`) |
| `...\targetdiff\models\common.py` | Graph construction, `batch_hybrid_edge_connection`, `knn_graph` |
| `...\targetdiff\datasets\__init__.py` | `get_dataset` + **`torch.load(split)`** (critical) |
| `...\targetdiff\datasets\pl_pair_dataset.py` | CrossDocked pocket–ligand LMDB dataset |
| `...\targetdiff\datasets\pl_data.py` | `ProteinLigandData`, `FOLLOW_BATCH`, `segment_coo` |
| `...\targetdiff\datasets\protein_ligand.py` | PDBBind `parse_sdf_file_mol` (property path) |
| `...\targetdiff\datasets\pdbbind.py` | PDBBind dataset (`torch.load(emb_path)`) |
| `...\targetdiff\utils\data.py` | PDB/SDF parsing, **`np.bool`** (critical for preprocessing) |
| `...\targetdiff\utils\train.py` | Optimizer/scheduler factories (`ExponentialLR_with_minLr`) |
| `...\targetdiff\utils\warmup.py` | `GradualWarmupScheduler` |
| `...\targetdiff\utils\transforms.py` / `transforms_prop.py` | Featurizers |
| `...\targetdiff\utils\reconstruct.py` | mol reconstruction (**openbabel** dep, eval path) |
| `...\targetdiff\utils\evaluation\sascorer.py` | **`rdkit.six`** import (eval path) |
| `...\targetdiff\configs\training.yml` | Default training config |
| `...\targetdiff\configs\sampling.yml` | Default sampling config |
| `...\targetdiff\environment.yaml` | Original pinned env (torch1.13/PyG2.2/py3.8) |

---

## Findings

### Severity: Critical (hard failure on the train/sample path)

**C-1. `torch.load` split file — `weights_only=True` default (torch 2.6+)**
- **File:** `datasets/__init__.py:18`
- **Code:** `split = torch.load(config.split)`
- **Issue:** PyTorch 2.6 flipped `torch.load` default to `weights_only=True`. The split file
  (`./data/crossdocked_pocket10_pose_split.pt`) is a dict of Python lists (`{'train': [...], 'test': [...]}`),
  which `weights_only=True` refuses to unpickle → `UnpicklingError` at dataset load. This runs on the
  **training path** (`train_diffusion.py` → `get_dataset`) and **sampling path** (`sample_diffusion.py`).
- **Fix:** `split = torch.load(config.split, weights_only=False)`

**C-2. `np.bool` removed (numpy ≥1.24)**
- **File:** `utils/data.py:156`
- **Code:** `'is_backbone': np.array(self.is_backbone, dtype=np.bool)`
- **Issue:** `np.bool` was removed in numpy 1.24; raises `AttributeError: module 'numpy' has no attribute 'bool'`.
  Hit during data **preprocessing** (`PocketLigandPairDataset._process` → `PDBProtein.to_dict_atom`). Only
  triggers if the processed LMDB does not already exist (i.e. first-time dataset build). Target numpy (≥1.26/2.x) breaks it.
- **Fix:** `dtype=bool` (or `dtype=np.bool_)`).

**C-3. PyG 2.8 dependency change: `torch-cluster` → `pyg-lib` for `knn_graph`/`radius_graph`**
- **Files:** `models/egnn.py:99`, `models/common.py:199`, `models/uni_transformer.py:278-280`,
  `utils/transforms_prop.py:123`, `models/property_pred/prop_egnn.py:76`
- **Issue:** PyG 2.8 removed the `torch-cluster`/`torch-spline-conv` dependencies in favor of `pyg-lib==0.7.0`.
  The `knn_graph(x, k=..., batch=batch, flow='source_to_target')` / `radius_graph(...)` calls themselves are
  **still valid** in PyG 2.8 (the `flow` and `k` kwargs are supported). No code change is required, but the
  environment **must** install `pyg-lib==0.7.0` (matching cu128) or a compatible `torch-cluster`; otherwise
  `knn_graph` fails with an ImportError at graph construction.
- **Fix:** env-level: add `pyg-lib==0.7.0` (cu128) to the target env.

### Severity: Moderate (breaks a code path that may be exercised)

**M-1. `rdkit.six` removed (rdkit ≥2023.09)**
- **File:** `utils/evaluation/sascorer.py:22-23`
- **Code:** `from rdkit.six.moves import cPickle` / `from rdkit.six import iteritems`
- **Issue:** rdkit dropped the vendored `six` module in 2023.09. On a modern rdkit (2024.x/2025.x) this raises
  `ImportError: No module named 'rdkit.six'`. Only reached via `scoring_func.get_chem` → `compute_sa_score`,
  i.e. the **evaluation** path (`evaluate_diffusion.py`), not training.
- **Fix:** replace with `import pickle` + `pickle.load` and `for k, v in fps.items():`. (Or pin rdkit==2022.03.2.)

**M-2. Latent `self.r` undefined in radius branch**
- **File:** `models/uni_transformer.py:278` (also `models/egnn.py:97` is commented out)
- **Code:** `edge_index = radius_graph(x, r=self.r, batch=batch, flow='source_to_target')`
- **Issue:** `self.r` is never assigned in `UniTransformerO2TwoUpdateGeneral.__init__` (only `self.r_max`).
  If a config sets `cutoff_mode: radius`, this raises `AttributeError`. The default `configs/training.yml`
  uses `cutoff_mode: knn`, so the default path is safe — but it is a real landmine for any radius config.
- **Fix:** set `self.r = self.r_max` in `__init__`, or change the call to `r=self.r_max`.

**M-3. `torch.load` in PDBBind embedding path**
- **File:** `datasets/pdbbind.py:33`
- **Code:** `self.emb = torch.load(self.emb_path)`
- **Issue:** Same `weights_only=True` default issue. Only reached when `emb_path` is provided (property-prediction
  / likelihood embedding path), not the core train/sample path. Embeddings are dicts of tensors, so `weights_only=True`
  may actually succeed, but it is fragile.
- **Fix:** `torch.load(self.emb_path, weights_only=False)`.

### Severity: Minor (deprecation warnings / non-breaking / optional)

**m-1. `torch.norm(p=2, dim=-1)` deprecation**
- **Files:** `models/common.py:172`, `models/uni_transformer.py:176,191,308`, `models/property_pred/prop_egnn.py:77`
- **Issue:** `torch.norm` is deprecated in torch 2.x in favor of `torch.linalg.vector_norm`. Still works (warning only).
- **Fix (optional):** `torch.linalg.vector_norm(x, dim=-1, keepdim=True)`.

**m-2. `ExponentialLR` `verbose` arg (torch 2.2+ deprecation)**
- **File:** `utils/train.py:13,17`
- **Code:** `super().__init__(optimizer, gamma, last_epoch, verbose)` and `get_lr()` using `_get_lr_called_within_step`
- **Issue:** In torch 2.2+ the `verbose` parameter is deprecated (kept as `verbose='deprecated'`); still accepted
  through torch 2.7, so **not a hard break**. Only the `expmin`/`expmin_milestone` scheduler types use this class;
  the default config uses `plateau` (ReduceLROnPlateau), which is unaffected.
- **Fix (optional):** drop the `verbose` positional arg / rely on `get_last_lr()`.

**m-3. `torch.sort(batch_ctx, stable=True)`**
- **File:** `models/common.py:86`
- **Issue:** `stable=True` is supported in torch 2.x. No change needed.

**m-4. `torch_geometric.loader.DataLoader` `follow_batch`/`exclude_keys`**
- **Files:** `scripts/train_diffusion.py:87-93`, `utils/misc_prop.py`
- **Issue:** `follow_batch`/`exclude_keys` remain supported in PyG 2.8 `DataLoader` (PyG 2.6+ recommends passing
  them to the loader rather than to `Batch.from_data_list`). No breakage; may emit a deprecation hint in newer PyG.
- **Fix:** none required.

**m-5. `.item()` calls on scalar tensors**
- **Files:** `models/common.py:18,159,186`, `models/molopt_score_model.py:125,316,412,431,488,640`
- **Issue:** All `.item()` calls are on scalar tensors (e.g. `offset[1]-offset[0]`, `batch.max()`), which is valid
  in torch 2.x. No change needed. (`.item()` on non-scalar throws in all torch versions; none found here.)

**m-6. `environment.yaml` pins are obsolete**
- **File:** `environment.yaml`
- **Issue:** Pins `python=3.8.16`, `pytorch=1.13.1`, `pyg=2.2.0`, `torch-scatter=2.1.0`, `cuda11.6`. These are the
  *original* env; the target env replaces them. Do not reuse this file as-is. `numpy=1.24.3` already lacks `np.bool`,
  confirming C-2 is latent even in the original env (only masked because preprocessed LMDBs already exist).
- **Fix:** provide a new `environment.yaml` for the target env (torch2.7+cu128, PyG2.8, torch_scatter/torch_sparse cu128, pyg-lib, numpy≥1.26, rdkit≥2023.09).

---

## Data-loading `torch.load` audit (weights_only)

| File:line | Call | weights_only flag | Path | Action |
|---|---|---|---|---|
| `datasets/__init__.py:18` | `torch.load(config.split)` | **missing** | **train + sample** | **add `weights_only=False` (CRITICAL)** |
| `datasets/pdbbind.py:33` | `torch.load(self.emb_path)` | missing | property/embedding | add `weights_only=False` |
| `scripts/sample_diffusion.py:136` | `torch.load(..., weights_only=False)` | present | sample | OK |
| `scripts/sample_for_pocket.py:52` | `torch.load(..., weights_only=False)` | present | sample | OK |
| `scripts/likelihood_est_diffusion.py:161` | `torch.load(..., weights_only=False)` | present | likelihood | OK |
| `scripts/evaluate_diffusion.py:70` | `torch.load(..., weights_only=False)` | present | eval | OK |
| `scripts/evaluate_from_meta.py:106,108` | `torch.load(..., weights_only=False)` | present | eval | OK |
| `scripts/dock_baseline.py:50` | `torch.load(..., weights_only=False)` | present | docking | OK |
| `scripts/property_prediction/eval_prop.py:29`, `inference.py:71` | `torch.load(..., weights_only=False)` | present | property | OK |
| `scripts/data_preparation/split_pl_dataset.py:54` | `torch.load(args.fixed_split)` | missing | data prep | add `weights_only=False` |

**Only `datasets/__init__.py:18` is on the core train/sample path and is a hard failure.**

---

## File classification (core vs pure-inference/eval)

**Core training path (must run for P1):**
- `scripts/train_diffusion.py`
- `scripts/sample_diffusion.py`, `scripts/sample_for_pocket.py`
- `models/molopt_score_model.py`, `models/uni_transformer.py`, `models/egnn.py`, `models/common.py`
- `datasets/__init__.py`, `datasets/pl_pair_dataset.py`, `datasets/pl_data.py`
- `utils/data.py`, `utils/misc.py`, `utils/train.py`, `utils/warmup.py`, `utils/transforms.py`
- `utils/evaluation/atom_num.py` (imported by `sample_diffusion.py`)

**Pure inference / eval / property (NOT needed for training; can be patched later):**
- `scripts/evaluate_diffusion.py`, `evaluate_from_meta.py`, `likelihood_est_diffusion.py`, `dock_baseline.py`, `dock_testset.py`
- `utils/reconstruct.py`, `utils/evaluation/*` (`sascorer`, `scoring_func`, `docking_*`, `analyze`, `eval_*`, `similarity`)
- `models/property_pred/*`, `utils/misc_prop.py`, `utils/transforms_prop.py`, `utils/visualize.py`
- `datasets/pdbbind.py`, `datasets/protein_ligand.py`
- `scripts/property_prediction/*`, `scripts/data_preparation/*`

---

## Prioritized minimal edit set (to get `train_diffusion.py` + `sample_diffusion.py` running)

**Required (must do):**
1. `datasets/__init__.py:18` → `torch.load(config.split, weights_only=False)` — **fixes hard startup failure.**
2. `utils/data.py:156` → `dtype=np.bool` → `dtype=bool` — **fixes first-time dataset preprocessing** (do this before building the LMDB).
3. Env: install `pyg-lib==0.7.0` (cu128) alongside PyG 2.8 (for `knn_graph`), plus cu128 `torch_scatter`/`torch_sparse`. **No source change, but required for graph construction.**

**Recommended (defensive, low risk):**
4. `models/uni_transformer.py:278` → set `self.r = self.r_max` (or `r=self.r_max`) to deactivate the radius landmine.
5. `datasets/pdbbind.py:33` → add `weights_only=False` (embedding path).
6. `scripts/data_preparation/split_pl_dataset.py:54` → add `weights_only=False`.

**Eval/property path (only if you run evaluation):**
7. `utils/evaluation/sascorer.py:22-23` → replace `rdkit.six` imports with `pickle`/`.items()`.
8. `utils/train.py:13,17` → drop deprecated `verbose` arg (optional; non-breaking).

**Estimated minimal-edit count to get train+sample running on torch2.7+cu128+PyG2.8:**
- **2 source edits** (items 1–2) + **1 env change** (item 3).
- Plus **2 defensive edits** (items 4–5) if you want robustness.
- Total ≈ **3–5 edits** for the core path; **2 more** (items 7–8) if you also run evaluation.

---

## Identified Risks / Ambiguities

- **PyG 2.8 + torch 2.7 compatibility:** PyG 2.8 dropped support for torch 2.8 (supports 2.7 and 2.9–2.12). Since the
  target is torch **2.7.0**, PyG 2.8 is valid. If anyone later moves to torch 2.8, they must pin `torch-geometric==2.7.*`.
- **`torch_scatter`/`torch_sparse` wheel availability:** the vendored code imports `scatter_sum`, `scatter_mean`,
  `scatter_softmax`, `scatter_add`, `scatter`, `segment_coo`. All exist in current `torch_scatter`, but cu128 wheels
  must be installed; verify the exact wheel tag at install time.
- **`np.bool` latent even in original env:** the original `numpy=1.24.3` already removed `np.bool`; the original
  workflow only works because preprocessed LMDBs already exist. This confirms item 2 is essential before any fresh
  data build.
- **`openbabel` dependency** (`utils/reconstruct.py`) is a native dep used on the eval/sample-reconstruction path;
  it is not needed for training but is required for `sample_for_pocket.py` reconstruction.
- **Config `scheduler.type`:** default `plateau` avoids the deprecated `ExponentialLR` `verbose` arg; only
  `expmin`/`expmin_milestone` configs would hit the (non-breaking) deprecation.
