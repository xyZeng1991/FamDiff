#!/usr/bin/env python
# deploy/mc_pt_extract.py -- P1c: verify G2 MolCRAFT generated.pt (3 seeds)
# and extract a deterministic 30-pocket x 100-mol subset to
# data/baseline_sel/mc_src/s<seed>/pocketK_sM.sdf for the 4-receptor panel.
#
# Rationale: G2 sampling outputs survived at
# vendor/MolCRAFT/MolCRAFT/logs/$USER_bfn_sbdd/fgfr2_full/s<seed>/
# test_outputs_v1/<ts>/generated.pt (same molecules as the frozen G2 CSVs,
# last.ckpt = epoch14, num_samples=100/pocket, sample_steps=100, ref atoms).
# Using them avoids GPU resampling and keeps the panel molecule set exactly
# consistent with G2 frozen numbers. Exits nonzero if any pt is unreadable or
# has < 30 pockets with >= 50 valid mols (fallback then = GPU resample).
import collections
import glob
import json
import os
import sys

import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

RUN = "/data/home/$USER/run"
OUT_BASE = os.path.join(RUN, "data/baseline_sel/mc_src")
N_POCKETS = 30
PER_POCKET = 100


def main():
    ok_all = True
    for seed in (2021, 2022, 2023):
        cands = sorted(glob.glob(os.path.join(
            RUN, "vendor/MolCRAFT/MolCRAFT/logs/$USER_bfn_sbdd/fgfr2_full",
            "s%d" % seed, "test_outputs_v1", "*", "generated.pt")))
        if not cands:
            print("[mc-extract] s%d: NO generated.pt" % seed)
            ok_all = False
            continue
        path = cands[-1]
        data = torch.load(path, map_location="cpu", weights_only=False)
        groups = collections.OrderedDict()
        for i, it in enumerate(data):
            lf = it.get("ligand_filename")
            if it.get("mol") is not None and lf:
                groups.setdefault(lf, []).append(it)
        pockets = sorted(groups)
        print("[mc-extract] s%d: %s mols=%d pockets=%d "
              "(per-pocket min/max=%d/%d)"
              % (seed, os.path.basename(os.path.dirname(path)), len(data),
                 len(pockets),
                 min(len(v) for v in groups.values()) if groups else 0,
                 max(len(v) for v in groups.values()) if groups else 0))
        usable = [p for p in pockets if len(groups[p]) >= 50]
        if len(usable) < N_POCKETS:
            print("[mc-extract] s%d: only %d usable pockets (<%d)"
                  % (seed, len(usable), N_POCKETS))
            ok_all = False
            continue
        out_dir = os.path.join(OUT_BASE, "s%d" % seed)
        os.makedirs(out_dir, exist_ok=True)
        pmap = {}
        n_written = 0
        for k, pk in enumerate(sorted(pockets)[:N_POCKETS]):
            pmap["pocket%d" % k] = {"ligand_filename": pk,
                                    "n_avail": len(groups[pk])}
            items = groups[pk][:PER_POCKET]
            for m, it in enumerate(items):
                mol = it["mol"]
                fn = os.path.join(out_dir, "pocket%d_s%03d.sdf" % (k, m))
                w = Chem.SDWriter(fn)
                w.write(mol)
                w.close()
                n_written += 1
        with open(os.path.join(OUT_BASE, "s%d_pocket_map.json" % seed),
                  "w") as f:
            json.dump({"generated_pt": path, "n_pockets": N_POCKETS,
                       "per_pocket": PER_POCKET, "n_written": n_written,
                       "pockets": pmap}, f, indent=1)
        print("[mc-extract] s%d: wrote %d SDFs -> %s"
              % (seed, n_written, out_dir))
    print("=== MC_EXTRACT_%s ===" % ("OK" if ok_all else "FAIL"))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
