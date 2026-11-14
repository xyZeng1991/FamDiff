"""Full converter: TargetDiff lmdb -> FLOWR .smol (train/val/test).

Reads crossdocked_pocket10_pose_split.pt position indices, builds one
PocketComplex per entry (order-preserving RDKit ligand rebuild + biotite
ProteinPocket), buckets by split, writes {train,val,test}.smol via
PocketComplexBatch.to_bytes().

Usage (sbatch): python lmdb2smol_full.py
"""
import sys, pickle, random, traceback
from pathlib import Path

sys.path.insert(0, "/data/home/$USER/run/vendor/FLOWR")

import numpy as np
import torch
import lmdb
import biotite.structure as struc
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from flowr.util.pocket import PocketComplex, ProteinPocket, PocketComplexBatch
from flowr.util.molrepr import GeometricMol

LMDB_PATH = "/data/home/$USER/run/data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
SPLIT_PATH = "/data/home/$USER/run/data/crossdocked_pocket10_pose_split.pt"
OUT_DIR = Path("/data/home/$USER/run/data/flowr_crossdock_smol")

Z2SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br"}
BOND_INT2CHEM = {
    1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC,
}


def build_complex(d):
    # ---- ligand ----
    n = len(d["ligand_element"])
    rw = Chem.RWMol()
    for i in range(n):
        rw.AddAtom(Chem.Atom(Z2SYM[int(d["ligand_element"][i])]))
    idx = d["ligand_bond_index"]
    bt = d["ligand_bond_type"]
    seen = set()
    aro = [False] * n
    for k in range(idx.shape[1]):
        a, b = int(idx[0, k]), int(idx[1, k])
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        if int(bt[k]) == 4:
            aro[a] = aro[b] = True
            rw.AddBond(a, b, Chem.BondType.AROMATIC)
        else:
            rw.AddBond(a, b, BOND_INT2CHEM.get(int(bt[k]), Chem.BondType.SINGLE))
    for i in range(n):
        if aro[i]:
            rw.GetAtomWithIdx(i).SetIsAromatic(True)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Chem.rdchem.KekulizeException:
        # 源数据芳香环无法凯库化（OpenBabel 重原子产物的已知怪癖）：
        # 跳过 KEKULIZE/SETAROMATICITY 两步，保留芳香标志，芳香原子禁用隐式氢
        skip = (Chem.SanitizeFlags.SANITIZE_ALL
                ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
        Chem.SanitizeMol(mol, sanitizeOps=skip, catchErrors=True)
    if mol.GetNumAtoms() != n:
        raise ValueError(f"atom count mismatch {mol.GetNumAtoms()} != {n}")
    conf = Chem.Conformer(n)
    pos = d["ligand_pos"]
    if isinstance(pos, torch.Tensor):
        pos = pos.tolist()
    for i, p in enumerate(pos):
        conf.SetAtomPosition(i, [float(p[0]), float(p[1]), float(p[2])])
    mol.AddConformer(conf)
    gmol = GeometricMol.from_rdkit(mol, kekulize=True)

    # ---- pocket ----
    pn = len(d["protein_element"])
    pname = d["protein_atom_name"]
    if isinstance(pname, (np.ndarray, torch.Tensor)):
        pname = [str(x) for x in pname]
    aat = d["protein_atom_to_aa_type"]
    bb = d["protein_is_backbone"]
    if isinstance(bb, torch.Tensor):
        bb = bb.tolist()

    arr = struc.AtomArray(pn)
    arr.coord = np.asarray(d["protein_pos"], dtype=np.float32)
    arr.element = np.array([Z2SYM[int(x)] for x in d["protein_element"]], dtype=object)
    arr.atom_name = np.array([str(x) for x in pname], dtype=object)
    res_id = np.zeros(pn, dtype=int)
    rid, prev = 1, None
    for i in range(pn):
        key = (int(aat[i]), bool(bb[i]))
        if prev is not None and key != prev:
            rid += 1
        res_id[i] = rid
        prev = key
    arr.res_id = res_id
    arr.res_name = np.array([f"AA{int(aat[i])}" for i in range(pn)], dtype=object)
    arr.hetero = np.zeros(pn, dtype=bool)

    pairs = []
    for i in range(pn - 1):
        if res_id[i] == res_id[i + 1]:
            pairs.append([i, i + 1, 0])
    bonds_obj = struc.BondList(pn, np.asarray(pairs, dtype=np.uint32).reshape(-1, 3)) \
        if pairs else struc.BondList(pn)
    pocket = ProteinPocket(arr, bonds=bonds_obj, str_id=str(d["protein_filename"]))
    return PocketComplex(ligand=gmol, holo=pocket, metadata={
        "system_id": str(d["protein_filename"]), "split": "train"})


if __name__ == "__main__":
    split = torch.load(SPLIT_PATH, weights_only=False)
    info = {k: len(v) for k, v in split.items()}
    print("split:", info, flush=True)

    train_ids = [int(i) for i in split["train"]]
    test_ids = [int(i) for i in split["test"]]
    rng = random.Random(42)
    val_ids = set(rng.sample(train_ids, min(300, len(train_ids))))
    bucket_map = {}
    for i in train_ids:
        bucket_map[i] = "val" if i in val_ids else "train"
    for i in test_ids:
        bucket_map[i] = "test"

    db = lmdb.open(LMDB_PATH, map_size=64 * (1024**3), subdir=False, readonly=True,
                   lock=False, readahead=False, meminit=False)
    buckets = {"train": [], "val": [], "test": []}
    fail, pos = 0, 0
    with db.begin() as txn:
        for _, v in txn.cursor():
            if pos in bucket_map:
                try:
                    d = pickle.loads(v)
                    c = build_complex(d)
                    buckets[bucket_map[pos]].append(c)
                except Exception as e:
                    fail += 1
                    if fail <= 10:
                        print(f"[fail@{pos}] {type(e).__name__}: {str(e)[:90]}", flush=True)
            pos += 1
            if pos % 20000 == 0:
                print(f"...{pos} scanned | train={len(buckets['train'])} "
                      f"val={len(buckets['val'])} test={len(buckets['test'])} fail={fail}",
                      flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, objs in buckets.items():
        batch = PocketComplexBatch.from_list(objs) if objs else None
        out = OUT_DIR / f"{name}.smol"
        if batch is not None:
            out.write_bytes(batch.to_bytes())
        print(f"wrote {out} ({len(objs)} complexes, "
              f"{out.stat().st_size / 1e6:.1f} MB)" if batch is not None else f"{name}: EMPTY",
              flush=True)
    print(f"ALL_DONE fail_total={fail}", flush=True)
