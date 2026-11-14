#!/usr/bin/env python
# deploy/ligand_validity.py -- molecule-level validity data for the six-way
# selectivity table (QA gate): for every (model, seed) re-derive the exact
# deterministic selection used by baseline_sel_dock (same select_ligands),
# load each selected SDF with RDKit (sanitize=False) and count heavy atoms.
# Output: data/baseline_sel/validity/<model>_<seed>_heavy.json
#   {"model","seed","n_selected","n_invalid","n_lt8","min","median",
#    "ligands": {ligand_id: n_heavy(-1=unreadable)}}
# armC: per-pocket mols.sdf under <root>/round1/pocket_XXX/mols.sdf,
# ligand ids r1pXXX_mYYY in supplier order.
# Run: dock/targetdiff env python (rdkit). CPU-light, one core.
import argparse
import faulthandler
import glob
import json
import os
import re
import statistics
import sys

faulthandler.enable()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_sel_dock as bsd  # noqa: E402

RUN = "/data/home/$USER/run"
OUT = os.path.join(RUN, "data/baseline_sel")
MC_NOTE_ROOT = os.path.join(OUT, "mc_src")

BASELINE_SPECS = [
    ("diffsbdd", "s2021", os.path.join(OUT, "diffsbdd_src"), "s2021/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
    ("diffsbdd", "s2022", os.path.join(OUT, "diffsbdd_src"), "s2022/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
    ("diffsbdd", "s2023", os.path.join(OUT, "diffsbdd_src"), "s2023/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
    ("flowr", "s2021", os.path.join(RUN, "data/flowr_gen"), "s2021/sdf/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
    ("flowr", "s2022", os.path.join(RUN, "data/flowr_gen"), "s2022/sdf/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
    ("flowr", "s2023", os.path.join(RUN, "data/flowr_gen"), "s2023/sdf/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
    ("p2mol", "s2021", os.path.join(RUN, "data/p2mol_gen"), "s2021/id_*/sample_*/SDF/*.sdf", r"id_(\d+)/"),
    ("p2mol", "s2022", os.path.join(RUN, "data/p2mol_gen"), "s2022/id_*/sample_*/SDF/*.sdf", r"id_(\d+)/"),
    ("p2mol", "s2023", os.path.join(RUN, "data/p2mol_gen"), "s2023/id_*/sample_*/SDF/*.sdf", r"id_(\d+)/"),
    ("molcraft", "s2021", MC_NOTE_ROOT, "s2021/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
    ("molcraft", "s2022", MC_NOTE_ROOT, "s2022/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
    ("molcraft", "s2023", MC_NOTE_ROOT, "s2023/*.sdf", r"pocket(\d+)_s\d+\.sdf$"),
]
ARMC_SPECS = [
    ("armC", "s2021", os.path.join(RUN, "data/armB_gen_v2")),
    ("armC", "s2022", os.path.join(RUN, "data/armC_sel_2022")),
    ("armC", "s2023", os.path.join(RUN, "data/armC_sel_2023")),
]


class A:
    pass


def n_heavy(path):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromMolFile(path, sanitize=False)
    except Exception:
        return -1
    if m is None:
        return -1
    return int(m.GetNumHeavyAtoms())


def out_path(model, seed):
    d = os.path.join(OUT, "validity")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "%s_%s_heavy.json" % (model, seed))


def already_done(model, seed):
    p = out_path(model, seed)
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)["n_selected"] > 0
        except Exception:
            return False
    return False


def run_baseline(model, seed, root, g, rx):
    if already_done(model, seed):
        print("[validity] %-9s %s: SKIP (done)" % (model, seed), flush=True)
        return
    a = A()
    a.sdf_root, a.glob, a.pocket_regex = root, g, rx
    a.per_pocket, a.limit = 100, 3000
    selected, npocket, per_pocket, n_files = bsd.select_ligands(a)
    ligs = {}
    n = 0
    for rel in sorted(selected):
        ligs[bsd.ligand_id_from_relpath(rel)] = n_heavy(os.path.join(root, rel))
        n += 1
        if n % 500 == 0:
            print("[validity]   %s/%s ... %d/%d" % (model, seed, n, len(selected)),
                  flush=True)
    dump(model, seed, ligs, npocket, per_pocket, n_files)


def _sdf_blocks(path):
    """Yield SDF record blocks in file order (index-aligned even if a record
    fails to parse -- SDMolSupplier SKIPS bad records which shifts indices)."""
    block = []
    with open(path, errors="replace") as f:
        for line in f:
            block.append(line)
            if line.strip() == "$$$$":
                yield "".join(block)
                block = []
    if block:
        yield "".join(block)


def run_armc(model, seed, root):
    if already_done(model, seed):
        print("[validity] %-9s %s: SKIP (done)" % (model, seed), flush=True)
        return
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    ligs = {}
    npocket = 0
    for pk_dir in sorted(glob.glob(os.path.join(root, "round1", "pocket_*"))):
        pid = int(os.path.basename(pk_dir).split("_")[-1])
        npocket += 1
        p = os.path.join(pk_dir, "mols.sdf")
        if not os.path.exists(p):
            continue
        for block in _sdf_blocks(p):
            stripped = block.strip()
            if not stripped:
                continue
            title = stripped.splitlines()[0].strip()
            if not re.match(r"^r1p\d+_m\d+$", title):
                continue  # not a ligand record title; skip
            try:
                m = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
            except Exception:
                m = None
            ligs[title] = -1 if m is None else int(m.GetNumHeavyAtoms())
    dump(model, seed, ligs, npocket, None, None)


def dump(model, seed, ligs, npocket, per_pocket, n_files):
    vals = [v for v in ligs.values() if v > 0]
    out = {
        "model": model, "seed": seed,
        "n_pockets": npocket, "per_pocket_cap": per_pocket, "n_files": n_files,
        "n_selected": len(ligs),
        "n_invalid": sum(1 for v in ligs.values() if v < 0),
        "n_lt8": sum(1 for v in ligs.values() if 0 <= v < 8),
        "min": min(vals) if vals else None,
        "median": statistics.median(vals) if vals else None,
        "ligands": ligs,
    }
    d = os.path.join(OUT, "validity")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "%s_%s_heavy.json" % (model, seed))
    with open(p, "w") as f:
        json.dump(out, f)
    print("[validity] %-9s %s: n=%d invalid=%d lt8=%d min=%s median=%s -> %s"
          % (model, seed, len(ligs), out["n_invalid"], out["n_lt8"],
             out["min"], out["median"], p), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    for spec in BASELINE_SPECS:
        if only and ("baseline:" + spec[0]) not in only and "all" not in only:
            continue
        run_baseline(*spec)
    for spec in ARMC_SPECS:
        if only and ("armc:" + spec[1]) not in only and "all" not in only:
            continue
        run_armc(*spec)
    print("VALIDITY_ALL_DONE")


if __name__ == "__main__":
    main()
