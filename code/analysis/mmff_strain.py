#!/usr/bin/env python3
"""MMFF94 strain-energy audit of generated molecules (geometry quality check).

For every arm: read the generated 3D conformers, compute MMFF94 energy before
and after full minimization (maxIters=2000). Reports:
  - MMFF parameter coverage / sanitization success
  - E_after per heavy atom  (intrinsic strain proxy)
  - relaxation energy E_before - E_after (how far the generated geometry sits
    from its own force-field minimum)
Deterministic subsample: even stride over sorted files+molecule indices.
"""
import glob
import json
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repository root; data at ROOT/'data'
ARMS = {
    "famdiff_label_B1": f"{ROOT}/data/b1/normal",
    "famdiff_add_v1": f"{ROOT}/data/gen_archive/sanity_gen/normal",
    "famdiff_film_v2": f"{ROOT}/data/gen_archive/sanity_gen_v2/normal",
    "famdiff_ctx_v3": f"{ROOT}/data/gen_archive/sanity_gen_v3/normal",
    "base_seed2022": f"{ROOT}/data/gen_archive/armC_sel_2022/round1",
    "base_seed2023": f"{ROOT}/data/gen_archive/armC_sel_2023/round1",
}
PER_ARM = int(sys.argv[1]) if len(sys.argv) > 1 else 500


def arm_records(root, per_arm):
    files = sorted(glob.glob(root + "/**/mols.sdf", recursive=True))
    if not files:
        files = sorted(glob.glob(root + "/**/*.sdf", recursive=True))
    recs = []  # (file_idx, mol_idx) for stride sampling
    suppliers = []
    for fi, p in enumerate(files):
        supp = Chem.SDMolSupplier(p, removeHs=False, sanitize=True)
        suppliers.append((fi, supp))
        for mi, m in enumerate(supp):
            if m is not None and m.GetNumConformers() > 0:
                recs.append((fi, mi))
    if per_arm and len(recs) > per_arm:
        step = len(recs) / per_arm
        keep = {recs[int(i * step)] for i in range(per_arm)}
        recs = sorted(keep)
    return files, suppliers, recs


def mmff_energy(m, has_h):
    if not has_h:
        m = Chem.AddHs(m, addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(m)
    if props is None:
        return None
    e0 = AllChem.MMFFGetMoleculeForceField(m, props).CalcEnergy()
    AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    e1 = AllChem.MMFFGetMoleculeForceField(m, props).CalcEnergy()
    return e0, e1, m.GetNumHeavyAtoms()


def main():
    out = {"per_arm": PER_ARM, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}}
    for arm, root in ARMS.items():
        t0 = time.time()
        files, suppliers, recs = arm_records(root, PER_ARM)
        n_total = len(recs)
        e0s, e1s, relax, e1_heavy, fails, no_params = [], [], [], [], 0, 0
        n_with_h = 0
        cache = {}
        for fi, mi in recs:
            if fi not in cache:
                cache = {fi: Chem.SDMolSupplier(files[fi], removeHs=False, sanitize=True)}
            m = cache[fi][mi]
            if m is None or m.GetNumConformers() == 0:
                fails += 1
                continue
            has_h = all(a.GetTotalNumHs() == 0 for a in m.GetAtoms())
            if has_h:
                n_with_h += 1
            r = mmff_energy(m, has_h)
            if r is None:
                no_params += 1
                continue
            e0, e1, nh = r
            e0s.append(e0)
            e1s.append(e1)
            relax.append(e0 - e1)
            e1_heavy.append(e1 / nh)
        out["arms"][arm] = {
            "n_sdf_files": len(files), "n_valid_3d": n_total,
            "n_analyzed": len(e1s), "n_read_fail": fails, "n_no_mmff_params": no_params,
            "n_with_explicit_H": n_with_h,
            "E_before_mean": float(np.mean(e0s)) if e0s else None,
            "E_after_mean": float(np.mean(e1s)) if e1s else None,
            "E_after_per_heavy_median": float(np.median(e1_heavy)) if e1_heavy else None,
            "E_after_per_heavy_mean": float(np.mean(e1_heavy)) if e1_heavy else None,
            "relax_mean": float(np.mean(relax)) if relax else None,
            "relax_median": float(np.median(relax)) if relax else None,
            "relax_p90": float(np.percentile(relax, 90)) if relax else None,
            "sec": round(time.time() - t0, 1),
        }
        print(arm, out["arms"][arm]["n_analyzed"], "analyzed,",
              out["arms"][arm]["sec"], "s", flush=True)
    path = f"{ROOT}/code/figures/data/mmff_strain_summary.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
