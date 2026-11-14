# TargetDiff FGFR2 64-Pocket Data Pipeline Plan

**Scope:** Build and load a 64-pocket FGFR2 training subset from the CrossDocked
single-file lmdb, and point TargetDiff training at it. This plan is derived from a
read-only inspection of the vendored TargetDiff code in this directory.

---

## 1. How TargetDiff loads training data

### 1.1 Entry point and config keys

Training is driven by `scripts/train_diffusion.py`. The dataset is built via:

```python
dataset, subsets = get_dataset(config=config.data, transform=transform)
train_set, val_set = subsets['train'], subsets['test']
```

`datasets/__init__.py::get_dataset` reads `config.data`:

```python
name = config.name          # 'pl' -> PocketLigandPairDataset
root = config.path          # raw crossdocked directory (pocket10 tree)
...
if 'split' in config:
    split = torch.load(config.split)          # pose_split.pt
    subsets = {k: Subset(dataset, indices=v) for k, v in split.items()}
    return dataset, subsets
```

Config keys that matter (from `configs/training.yml`):

```yaml
data:
  name: pl
  path: ./data/crossdocked_v1.1_rmsd1.0_pocket10
  split: ./data/crossdocked_pocket10_pose_split.pt
  transform:
    ligand_atom_mode: add_aromatic
    random_rot: False
```

- `data.name == 'pl'` selects `PocketLigandPairDataset`.
- `data.path` is the *raw* (unprocessed) crossdocked directory. The actual lmdb path is
  **derived** from it (see §1.2), so you do *not* name the lmdb in the config.
- `data.split` is a `.pt` file holding `{'train': [...], 'val': [...], 'test': [...]}`
  lists of **integer indices** into the lmdb. `torch.utils.data.Subset` is applied on top.

### 1.2 The lmdb path derivation

`datasets/pl_pair_dataset.py::PocketLigandPairDataset.__init__`:

```python
self.raw_path = raw_path.rstrip('/')
self.index_path = os.path.join(self.raw_path, 'index.pkl')
self.processed_path = os.path.join(
    os.path.dirname(self.raw_path),
    os.path.basename(self.raw_path) + f'_processed_{version}.lmdb')   # version='final' default
```

So for `path=./data/crossdocked_v1.1_rmsd1.0_pocket10`, the lmdb is
`./data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb`. This matches the
supercomputer file exactly (single-file, `subdir=False`).

### 1.3 How the lmdb is read

`PocketLigandPairDataset._connect_db` opens the lmdb read-only:

```python
self.db = lmdb.open(self.processed_path, map_size=10*(1024**3), create=False,
                    subdir=False, readonly=True, lock=False, readahead=False, meminit=False)
with self.db.begin() as txn:
    self.keys = list(txn.cursor().iternext(values=False))   # keys in insertion order
```

`__getitem__` → `get_ori_data`:

```python
key = self.keys[idx]
data = pickle.loads(self.db.begin().get(key))   # value is a pickled dict
data = ProteinLigandData(**data)                # dict -> torch_geometric Data
data.id = idx
assert data.protein_pos.size(0) > 0
```

Then `train_diffusion.py` applies a `torch_geometric.transforms.Compose` of
`FeaturizeProteinAtom`, `FeaturizeLigandAtom(ligand_atom_mode)`, `FeaturizeLigandBond`,
and (optionally) `RandomRotation`.

---

## 2. Exact lmdb value schema

Each lmdb value is `pickle.dumps(data.to_dict())` where `data` is a
`ProteinLigandData` built in `PocketLigandPairDataset._process` from:

- `protein_dict = PDBProtein(pocket_pdb).to_dict_atom()` (prefix `protein_`)
- `ligand_dict = parse_sdf_file(ligand_sdf)` (prefix `ligand_`)
- `data.protein_filename`, `data.ligand_filename`
- `ligand_nbh_list` (auto-built in `ProteinLigandData.from_protein_ligand_dicts`)

The resulting dict (keys → type stored in the lmdb; all numpy arrays are converted to
`torch.Tensor` by `torchify_dict`, scalars/lists of str stay as-is):

| Key | Type | Source |
|-----|------|--------|
| `protein_element` | `torch.LongTensor` (int64) `[N_p]` | `PDBProtein.to_dict_atom()` |
| `protein_molecule_name` | `str` | PDB `HEADER` line, lowercased |
| `protein_pos` | `torch.FloatTensor` `[N_p, 3]` | protein atom coords (Å) |
| `protein_is_backbone` | `torch.BoolTensor` `[N_p]` | CA/C/N/O backbone mask |
| `protein_atom_name` | `list[str]` | atom names |
| `protein_atom_to_aa_type` | `torch.LongTensor` `[N_p]` | residue → AA index 0..19 |
| `ligand_smiles` | `str` | `Chem.MolToSmiles` |
| `ligand_element` | `torch.LongTensor` `[N_l]` | atomic numbers |
| `ligand_pos` | `torch.FloatTensor` `[N_l, 3]` | ligand coords (Å) |
| `ligand_bond_index` | `torch.LongTensor` `[2, E]` | undirected (both directions) |
| `ligand_bond_type` | `torch.LongTensor` `[E]` | 1=single,2=double,3=triple,4=arom |
| `ligand_center_of_mass` | `torch.FloatTensor` `[3]` | mass-weighted COM |
| `ligand_atom_feature` | `torch.LongTensor` `[N_l, 8]` | 8 family flags (Acceptor..ZnBinder) |
| `ligand_hybridization` | `list[str]` | e.g. `SP2`, `SP3` |
| `ligand_nbh_list` | `dict[int, list[int]]` | neighbor map from bond_index |
| `protein_filename` | `str` | e.g. `.../4i5h_A_rec_4i5h_..._pocket10.pdb` |
| `ligand_filename` | `str` | e.g. `.../4i5h_..._lig_tt_docked_0.sdf` |

**Key facts for subsetting:**

- The lmdb key is a **string integer index** `str(i)` (from `txn.put(key=str(i).encode(), ...)`),
  in insertion order. `self.keys` is read back in that same order, so positional lmdb index
  == the integer in the split file.
- `data.id` is assigned at load time (`get_ori_data`), it is **not** stored in the lmdb.
- The **PDB ID lives in `protein_filename` / `ligand_filename`** as the first 4 chars of the
  basename (see `split_pl_dataset.py::get_pdb_name` → `os.path.basename(fn)[:4]`).
- The pocket is a **10 Å pocket** (`extract_pockets.py --radius 10`): residues whose
  center-of-mass is within 10 Å of any ligand atom (`protein.query_residues_ligand(ligand, 10)`).
  The `pocket10` suffix in the names reflects this. The pocket protein atoms are stored
  directly as `protein_pos`; no runtime pocket extraction happens during training.

---

## 3. How the train/val/test split works

`pose_split.pt` (produced by `scripts/data_preparation/split_pl_dataset.py`) is a dict:

```python
{'train': [int lmdb indices], 'val': [int lmdb indices], 'test': [int lmdb indices]}
```

`datasets/__init__.py` wraps each list in `torch.utils.data.Subset(dataset, indices)`, and
`train_diffusion.py` uses `subsets['train']` and `subsets['test']` (note: the val split is
named `'test'` in the code — a known TargetDiff quirk; `'val'` is ignored by the training loop).

**Subsetting by PDB ID** therefore means: collect the lmdb integer indices whose
`protein_filename` basename starts with one of the 64 FGFR2 PDB IDs, and build a new
`pose_split.pt` with `train = those indices` (and optionally a small val/test subset).

---

## 4. Building the 64-pocket subset

Two equivalent approaches. Both are **read-only on the source lmdb**.

### Approach A — Filter-on-load (recommended, no new lmdb)

Write a new split file, then point `data.split` at it. The dataset class needs **no code
change** — only the `.pt` split and the `data.path` in the config:

```python
import os, pickle, torch, lmdb

LMDB = "/data/home/$USER/run/data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
PDB_IDS = [l.strip().lower() for l in open(
    "/data/home/$USER/run/data/trial_pocket64.txt") if l.strip()]   # e.g. 4i5h,4nd7,...

db = lmdb.open(LMDB, readonly=True, subdir=False, lock=False, readahead=False, meminit=False)
keys = list(db.begin().cursor().iternext(values=False))   # str keys, insertion order

keep = []
with db.begin() as txn:
    for k in keys:
        d = pickle.loads(txn.get(k))            # dict with protein_filename
        pdb = os.path.basename(d["protein_filename"])[:4].lower()
        if pdb in PDB_IDS:
            keep.append(int(k))                 # k is the string integer index

# Optional: hold out a few pockets for validation; here 10% as val, rest train
train = keep[:]                                 # or split into train/val as you like
val = []
torch.save({"train": train, "val": val, "test": []},
           "/data/home/$USER/run/data/fgfr2_64_pose_split.pt")
print(f"kept {len(keep)} pairs for {len(PDB_IDS)} pockets")
```

> Note: `pickle` here is the plain Python pickle used by TargetDiff (`pickle.dumps` /
> `pickle.loads`); the values are regular pickled dicts, **not** `torch.save`/`torch.load`,
> so no `weights_only` issue arises for the lmdb itself. The `weights_only` concern applies
> only to the `.pt` split file (see §6).

### Approach B — Build a dedicated 64-pocket lmdb

If you prefer a standalone small lmdb, write a new single-file lmdb with the same value
schema. The cleanest way is to reuse the existing processing code path: create a new raw
directory layout and let `PocketLigandPairDataset._process` build it. Concretely:

1. Make `data/crossdocked_v1.1_rmsd1.0_pocket10_fgfr2/index.pkl` containing
   `[(pocket_fn, ligand_fn, rmsd), ...]` for the 64 pockets only (paths relative to that dir),
   plus the copied `_pocket10.pdb` and `.sdf` files for those 64 pockets.
2. Point `data.path` at that directory. On first `__len__`, `PocketLigandPairDataset` will
   auto-generate `crossdocked_v1.1_rmsd1.0_pocket10_fgfr2_processed_final.lmdb`.
3. Write a `pose_split.pt` covering only those indices (all → train, or a small val holdout).

This keeps the schema byte-for-byte identical because it reuses the exact same
`_process` routine. The snippet above (filtering the existing full lmdb) is simpler and
avoids re-parsing PDB/SDF, so **Approach A is preferred**.

---

## 5. Config changes to train on the 64-pocket subset

Edit `configs/training.yml` (or better, create `configs/training_fgfr2.yml`):

```yaml
data:
  name: pl
  path: ./data/crossdocked_v1.1_rmsd1.0_pocket10     # unchanged (derives the full lmdb name)
  split: ./data/fgfr2_64_pose_split.pt               # NEW: 64-pocket split
  transform:
    ligand_atom_mode: add_aromatic
    random_rot: False
```

- Keep `data.path` pointing at the pocket10 raw dir so the derived lmdb filename matches
  the supercomputer file (or, if you copy the lmdb into `./data/`, keep the same basename).
- Replace `data.split` with the new `fgfr2_64_pose_split.pt`.
- Optionally reduce `train.max_iters`, `train.batch_size`, and `train.val_freq` for a small
  64-pocket run (e.g. `max_iters: 200000`, `batch_size: 4`, `val_freq: 500`).
- **No `datasets/*.py` code changes are required** — subsetting is entirely via the split file.

Launch:

```bash
python scripts/train_diffusion.py configs/training_fgfr2.yml --logdir ./logs_diffusion --tag fgfr2_64
```

---

## 6. `torch.load(weights_only)` issue in loading `pose_split.pt`

`datasets/__init__.py` and `split_pl_dataset.py` call `torch.load(config.split)` /
`torch.load(args.fixed_split)` **without** a `weights_only` argument.

- On **PyTorch ≥ 2.6**, the default for `torch.load` is `weights_only=True`, which will
  **fail** on a plain dict-of-lists `.pt` because the unpickler rejects general Python
  containers (`_pickle.UnpicklingError: Weights only load failed ... unsupported global`).
- On earlier PyTorch, `weights_only` defaults to `False` and it loads fine.

**Fix (choose one):**
1. **Save the new split with `weights_only`-safe content.** A dict of `list[int]` is already
   safe. Save it with `torch.save({"train": train, "val": val, "test": []}, path)` — plain
   lists of ints load fine under `weights_only=True`. (This is the recommended path; keep
   values as Python `list[int]`, not `torch.tensor`.)
2. **If the existing `crossdocked_pocket10_pose_split.pt` (or `split_by_name.pt`) must be
   loaded on PyTorch ≥ 2.6**, patch the two `torch.load` call sites to
   `torch.load(path, weights_only=False)` — but **do not modify vendored code** in this
   read-only pass; record it as a required one-line change when you actually train.

The lmdb itself is **not** affected by `weights_only` (it uses plain `pickle`), so only the
`.pt` split file is at risk.

---

## 7. Identified risks / notes

- **`'test'` vs `'val'` quirk:** `train_diffusion.py` reads `subsets['test']` as the
  validation loader. If you want a real val split, put those indices under the `'test'` key,
  or leave `'test'` empty and set `val_freq` high / disable validation.
- **Index stability:** lmdb integer indices are positional in `self.keys`. The split file
  must reference the **same lmdb file** you load, or indices will silently point at the wrong
  pockets. Always regenerate the split against the exact lmdb in use.
- **PDB ID parsing:** `protein_filename` basename's first 4 chars are the PDB ID (e.g.
  `4i5h_A_rec_...`). Lowercase both sides before matching (CrossDocked IDs are lowercase).
- **`ligand_nbh_list` must be present** in each value dict if you hand-build an lmdb; it is
  auto-generated only inside `from_protein_ligand_dicts`, so Approach A (copy existing
  values) is safer than hand-assembling dicts.
- **`protein_pos.size(0) > 0` assertion:** any pocket with zero protein atoms will crash
  `get_ori_data`; the original `_process` skips such entries, so the full lmdb is already clean.
- **10 Å pocket is baked in** at preprocessing time; no runtime pocket extraction. The 64
  FGFR2 pockets should already be `_pocket10.pdb` entries in the lmdb if they are part of
  the CrossDocked pocket10 set.

---

## 8. Adaptation blocker: `knn_graph`/`radius_graph` require pyg-lib (confirmed on supercomputer)

**Symptom (job 1461549, 2026-08-23):** `models/egnn.py:99`
`knn_graph(x, k=self.k, batch=batch, flow='source_to_target')` raises
`ImportError: knn_graph requires pyg-lib>=0.6.0`. pyg-lib is not installed and the compute
node is offline (env frozen via conda-pack), so torch_geometric's C++-backed neighbor search
cannot be used.

**Real scope — this is not just `egnn.py`.** `knn_graph` / `radius_graph` are imported and
used in **three** files, and the default `training.yml` (`model_type: uni_o2`, `cutoff_mode:
knn`) routes training through **`uni_transformer.py`**, not `egnn.py`:

| File:line | Call | Used when |
|-----------|------|-----------|
| `models/uni_transformer.py:280` | `knn_graph(x, k=self.k, batch=batch, flow='source_to_target')` | `cutoff_mode: knn` (**default**) |
| `models/uni_transformer.py:278` | `radius_graph(x, r=self.r, batch=batch, flow='source_to_target')` | `cutoff_mode: radius` |
| `models/egnn.py:99` | `knn_graph(x, k=self.k, batch=batch, flow='source_to_target')` | `cutoff_mode: knn` (EGNN variant) |
| `models/common.py:199` | `knn_graph(all_pos, k=k, flow='source_to_target')` | `cutoff_mode: hybrid` (inside `batch_hybrid_edge_connection`) |

All four must be replaced, since the same `ImportError` is triggered on import of the module
(`from torch_geometric.nn import radius_graph, knn_graph` at `egnn.py:5` and
`uni_transformer.py:5`).

### 8.1 Pure-torch replacement (preserves `flow='source_to_target'` semantics)

`knn_graph(x, k, batch, flow='source_to_target')` returns a `[2, num_edges]` index where the
**source** node is the `k` nearest neighbors and the **destination** is the query node
(`edge_index[0] = src = neighbors`, `edge_index[1] = dst = query`). A read-only reference
implementation already exists in `models/common.py::hybrid_edge_connection` (uses
`torch.topk` on a pairwise distance matrix). The batched, `flow='source_to_target'`-faithful
replacement is:

```python
import torch

def knn_graph_pure(x, k, batch, flow='source_to_target', loop=True):
    """torch-only replacement for torch_geometric.nn.knn_graph.

    x:     (N, 3) node coords (single batch) or (N, 3) with batch vector
    batch: (N,) int batch index, or None for a single graph
    Returns edge_index (2, E) with flow='source_to_target':
        edge_index[0] = src = k nearest neighbors of dst
        edge_index[1] = dst = query node
    """
    assert flow == 'source_to_target', 'only source_to_target flow implemented'
    if batch is None:
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    k = min(k, x.size(0)) if loop else min(k, x.size(0) - 1)
    all_src, all_dst = [], []
    for b in torch.unique(batch):
        idx = (batch == b).nonzero(as_tuple=False).view(-1)
        xb = x[idx]                                   # (N_b, 3)
        d = torch.cdist(xb, xb)                       # (N_b, N_b) pairwise
        if not loop:
            d = d + torch.eye(xb.size(0), device=xb.device) * 1e8  # mask self
        _, nbr = d.topk(k, dim=1, largest=False)      # (N_b, k) nearest
        src = idx[nbr].reshape(-1)                    # neighbors  (source)
        dst = idx.repeat_interleave(k)                # query      (destination)
        all_src.append(src); all_dst.append(dst)
    return torch.stack([torch.cat(all_src), torch.cat(all_dst)])
```

> Important: **`knn_graph`'s default is `loop=True`** (each node is its own nearest
> neighbor). TargetDiff's `_build_edge_type` and message passing assume the self-loop is
> present (the `edge_mlp` consumes `h[src]` and `h[dst]`; a node must see itself). Keep
> `loop=True` to match `knn_graph` exactly. Use `radius_graph_pure` analogously for the
> `radius` mode (`d < r`, excluding self, both directions or source_to_target as needed).

### 8.2 Minimal code changes required (when you actually train)

1. In `models/common.py`, `models/egnn.py`, `models/uni_transformer.py`: replace
   `from torch_geometric.nn import radius_graph, knn_graph` with the local pure-torch
   functions (or move them to `models/common.py` and import from there).
2. Replace each call site (table above) with `knn_graph_pure(x, k=self.k, batch=batch)` /
   `radius_graph_pure(...)`. The `flow='source_to_target'` argument is the default of the
   replacement, so the downstream `src, dst = edge_index` unpacking in `EnBaseLayer.forward`
   and `_build_edge_type` stays correct.
3. `models/common.py:199` (hybrid mode) needs the same swap, but since the default config
   uses `knn`, it is lower priority.

These are the **only** blockers between the frozen env and a working 64-pocket FGFR2
TargetDiff training run. The data pipeline itself (lmdb + split) needs no code changes — see
§4/§5.

---

## 9. Conclusion

TargetDiff loads training data from a single-file lmdb whose path is **derived** from
`data.path` (append `_processed_final.lmdb`). Its values are pickled dicts with the
`protein_*` / `ligand_*` schema in §2; the PDB ID is the first 4 chars of
`protein_filename`. The train/val/test selection is entirely controlled by the integer-index
split `.pt` file. To train on only the 64 FGFR2 pockets, **filter the lmdb by PDB ID into a
new `pose_split.pt` (Approach A)** and point `data.split` at it — no dataset code changes.
Watch the PyTorch ≥ 2.6 `weights_only=True` default when loading/saving `.pt` split files.
