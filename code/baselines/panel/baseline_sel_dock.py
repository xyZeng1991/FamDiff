#!/usr/bin/env python
# deploy/baseline_sel_dock.py -- B-line P1c: 4-receptor selectivity panel for
# baseline models (DiffSBDD / MolCRAFT / FLOWR / P2MOL) on existing or
# re-extracted SDF libraries.
#
# Protocol = FROZEN armC/sanity panel protocol (identical to
# fgfr2_model/guided_sampling.py cmd_dock_panel / sanity_dock_shard.py):
#   obabel -isdf -opdbqt --partialcharge gasteiger  ->
#   Vina dock(exhaustiveness=4, n_poses=5)  -> best pose (dock_e) ->
#   re-set ligand -> score() -> optimize() (minimize column).
#   Receptor pdbqt: obabel -ipdb -opdbqt -xr from crossdocked rec pdb
#   (FGFR3 from 4k33_rec.pdb). Boxes hardcoded (calib frozen).
# CSV schema: ligand,receptor,dock_e,score,minimize  (score = panel column).
#
# Subsampling red line: <= limit (default 3000) molecules per model per seed;
# per-pocket evenly-spaced stride pick; fully deterministic from the sorted
# file list so every receptor/slice sees the SAME ligand set (complete panels
# for Sel_norm).
#
# Subcommands:
#   dock   -- one (receptor, slice) worker; writes parts CSV; resumable
#   merge  -- parts -> data/baseline_sel/<model>/s<seed>_panel.csv
#
# Run with dock env python (/dev/shm/envs/dock/bin/python): vina+rdkit only.
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

FAMILIES = ("FGFR1", "FGFR2", "FGFR3", "FGFR4")
CD_POCKETS = "/data/home/$USER/run/data/crossdocked_pocket10"
REC_PDB = {
    "FGFR1": os.path.join(CD_POCKETS, "FGFR1_HUMAN_456_766_0", "1agw_A_rec.pdb"),
    "FGFR2": os.path.join(CD_POCKETS, "FGFR2_HUMAN_455_769_0", "1oec_A_rec.pdb"),
    "FGFR3": None,  # from baseline_sel rec dir (4k33_rec.pdb)
    "FGFR4": os.path.join(CD_POCKETS, "FGFR4_HUMAN_444_753_0", "4qqj_A_rec.pdb"),
}
BOX = {
    "FGFR1": ([85.51, 1.53, 9.81], [16.1, 12.0, 16.7]),
    "FGFR2": ([21.55, 38.4, 18.25], [17.5, 20.9, 13.8]),
    "FGFR3": ([27.55, 3.62, 35.82], [15.8, 19.0, 23.4]),
    "FGFR4": ([18.32, -18.88, 9.64], [17.4, 21.6, 12.2]),
}
DEFAULT_OBABEL = "/data/home/$USER/run/miniforge3/envs/targetdiff/bin/obabel"
BASE = "/data/home/$USER/run/data/baseline_sel"


def ligand_id_from_relpath(relpath):
    stem = os.path.splitext(relpath.replace("\\", "/"))[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:100]


def pick_even(items, k):
    if len(items) <= k:
        return list(items)
    step = float(len(items)) / k
    return [items[int(i * step)] for i in range(k)]


def select_ligands(args):
    pattern = os.path.join(args.sdf_root, args.glob)
    files = sorted(p for p in glob.glob(pattern, recursive=True)
                   if os.path.isfile(p))
    if not files:
        raise SystemExit("no SDF match: %s" % pattern)
    by_pocket = {}
    rx = re.compile(args.pocket_regex)
    for p in files:
        rel = os.path.relpath(p, args.sdf_root)
        m = rx.search(rel)
        if not m:
            continue
        by_pocket.setdefault(m.group(1), []).append(rel)
    if not by_pocket:
        raise SystemExit("pocket regex %s matched nothing under %s"
                         % (args.pocket_regex, pattern))
    npocket = len(by_pocket)
    per_pocket = min(args.per_pocket,
                     max(1, args.limit // npocket))
    selected = {}
    for pk in sorted(by_pocket):
        for rel in pick_even(by_pocket[pk], per_pocket):
            selected[rel] = pk
    if len(selected) > args.limit:  # safety net (uneven pockets)
        allrel = sorted(selected)
        keep = set(pick_even(allrel, args.limit))
        selected = {r: selected[r] for r in keep}
    return selected, npocket, per_pocket, len(files)


def write_manifest(args, selected, npocket, per_pocket, n_files):
    os.makedirs(args.out_dir, exist_ok=True)
    mf = os.path.join(args.out_dir, "%s_manifest.json" % args.seed_tag)
    if os.path.exists(mf):
        return mf
    payload = {
        "model": args.model,
        "seed_tag": args.seed_tag,
        "sdf_root": args.sdf_root,
        "glob": args.glob,
        "pocket_regex": args.pocket_regex,
        "ckpt_or_source": args.source_note,
        "n_files_matched": n_files,
        "n_pockets": npocket,
        "per_pocket_cap": per_pocket,
        "limit": args.limit,
        "n_selected": len(selected),
        "subsample_rule": "sorted relpath; per-pocket evenly-spaced stride; "
                          "pocket->(pocket, [relpaths]) mapping below",
        "protocol": {"vina": "python pkg", "exhaustiveness": args.exhaustiveness,
                     "n_poses": args.n_poses, "vina_cpu": 1,
                     "ligand_pdbqt": "obabel gasteiger",
                     "csv": "ligand,receptor,dock_e,score,minimize",
                     "boxes": {k: {"center": v[0], "size": v[1]}
                               for k, v in BOX.items()}},
        "pocket_members": {pk: sorted(r for r, p in selected.items()
                                      if p == pk)[:3]
                           for pk in sorted(set(selected.values()))[:5]},
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = mf + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, mf)
    return mf


def ensure_rec_pdbqt(rec, cache_dir, fgfr3_pdb, obabel):
    os.makedirs(cache_dir, exist_ok=True)
    pdbqt = os.path.join(cache_dir, "rec_%s.pdbqt" % rec)
    if os.path.exists(pdbqt) and os.path.getsize(pdbqt) > 0:
        # QA-hardening (2026-09-11): truncated-build check -- two s2023 jobs
        # docked against a partial FGFR3 pdbqt (weak-score collapse). A real
        # family receptor pdbqt has >1000 atom records; anything less is a
        # broken build -> delete and rebuild.
        try:
            n_at = sum(1 for l in open(pdbqt)
                       if l.startswith(("ATOM", "HETATM")))
        except OSError:
            n_at = 0
        if n_at >= 1000:
            return pdbqt
        print("[rec] suspicious %s (%d atoms) -- rebuilding" % (pdbqt, n_at),
              flush=True)
        try:
            os.remove(pdbqt)
        except OSError:
            pass
    src = fgfr3_pdb if rec == "FGFR3" else REC_PDB[rec]
    r = subprocess.run([obabel, "-ipdb", src, "-opdbqt", "-O", pdbqt, "-xr"],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not os.path.exists(pdbqt):
        raise RuntimeError("receptor pdbqt build fail %s: %s"
                           % (rec, r.stderr[-300:]))
    return pdbqt


def read_done(out_dir, seed_tag, rec):
    done = set()
    for path in glob.glob(os.path.join(
            out_dir, "parts", "%s_%s_sl*.csv" % (seed_tag, rec))):
        try:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("ligand"):
                        done.add(row["ligand"])
        except OSError:
            pass
    return done


def cmd_dock(args):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    selected, npocket, per_pocket, n_files = select_ligands(args)
    write_manifest(args, selected, npocket, per_pocket, n_files)
    rels = sorted(selected)
    mine = rels[args.slice::args.nslices]
    parts_dir = os.path.join(args.out_dir, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    part = os.path.join(parts_dir, "%s_%s_sl%d.csv"
                        % (args.seed_tag, args.receptor, args.slice))
    done = read_done(args.out_dir, args.seed_tag, args.receptor)
    todo = [r for r in mine if ligand_id_from_relpath(r) not in done]
    print("[bs-dock] %s/%s sl%d/%d sel=%d pockets=%d perpk=%d mine=%d "
          "todo=%d (files=%d)"
          % (args.model, args.seed_tag, args.slice, args.nslices,
             len(selected), npocket, per_pocket, len(mine), len(todo),
             n_files), flush=True)
    if not todo:
        print("=== NOTHING_TO_DO ===", flush=True)
        return 0

    tmp = os.path.join(args.tmpdir, "%s_%s_%s_sl%d_%d"
                       % (args.model, args.seed_tag, args.receptor,
                          args.slice, os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    obabel = os.environ.get("ARM_B_OBABEL", DEFAULT_OBABEL)
    rec_pdbqt = ensure_rec_pdbqt(args.receptor,
                                 os.path.join(args.tmpdir, "rec"),
                                 os.path.join(BASE, "rec", "4k33_rec.pdb"),
                                 obabel)
    from vina import Vina
    v = Vina(sf_name="vina", cpu=args.vina_cpu, verbosity=0)
    v.set_receptor(rigid_pdbqt_filename=rec_pdbqt)
    v.compute_vina_maps(center=BOX[args.receptor][0],
                        box_size=BOX[args.receptor][1])

    need_header = not (os.path.exists(part) and os.path.getsize(part) > 0)
    outf = open(part, "a", newline="")
    w = csv.writer(outf)
    if need_header:
        w.writerow(["ligand", "receptor", "dock_e", "score", "minimize"])
        outf.flush()
    t0 = time.time()
    n = 0
    for rel in todo:
        name = ligand_id_from_relpath(rel)
        row = _dock_one(v, name,
                        os.path.join(args.sdf_root, rel),
                        args.receptor, tmp, obabel,
                        args.exhaustiveness, args.n_poses)
        w.writerow(row)
        outf.flush()
        n += 1
        if n % 10 == 0:
            el = time.time() - t0
            print("[bs-dock] %s/%s %s sl%d %d/%d elapsed=%.0fs rate=%.3f/s"
                  % (args.model, args.seed_tag, args.receptor, args.slice,
                     n, len(todo), el, n / el), flush=True)
    outf.close()
    print("=== BS_DOCK_%s_%s_%s_SL%d_EXIT 0 rows=%d elapsed=%.0fs ==="
          % (args.model, args.seed_tag, args.receptor, args.slice, n,
             time.time() - t0), flush=True)
    return 0


def _dock_one(v, name, sdf_path, tgt, tmp, obabel, ex, n_poses):
    tag = "%s_%s_%d" % (tgt, name, os.getpid())
    pq = os.path.join(tmp, tag + ".pdbqt")
    pose = os.path.join(tmp, "pose_" + tag + ".pdbqt")
    try:
        r = subprocess.run([obabel, "-isdf", sdf_path, "-opdbqt", "-O", pq,
                            "--partialcharge", "gasteiger"],
                           capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or not os.path.exists(pq):
            return (name, tgt, "", "", "obabel_fail")
        # QA-hardening (2026-09-11): vina C++ hard-aborts (process death,
        # uncatchable in python) on empty/unparseable ligand pdbqt -- e.g.
        # diffsbdd s2021 had 2 such SDFs killing whole slice workers. Skip
        # them here as err rows instead.
        try:
            with open(pq) as f:
                if not any(l.startswith(("ATOM", "HETATM"))
                           for l in f):
                    return (name, tgt, "", "", "err:empty_pdbqt")
        except OSError:
            return (name, tgt, "", "", "err:pdbqt_read")
        v.set_ligand_from_file(pq)
        try:
            v.dock(exhaustiveness=ex, n_poses=n_poses)
        except TypeError:
            v.dock()
        de = float(v.energies(n_poses=1)[0][0])
        try:
            v.write_pose(pose, overwrite=True)
        except TypeError:
            v.write_pose(pose)
        v.set_ligand_from_file(pose)
        sc = float(v.score()[0])
        mn = float(v.optimize()[0])
        return (name, tgt, "%.3f" % de, "%.3f" % sc, "%.3f" % mn)
    except Exception as e:
        return (name, tgt, "", "", "err:%s" % type(e).__name__)
    finally:
        for f in (pq, pose):
            try:
                os.remove(f)
            except OSError:
                pass


def cmd_merge(args):
    parts = sorted(glob.glob(os.path.join(
        args.dir, "parts", "%s_*.csv" % args.seed_tag)))
    if not parts:
        raise SystemExit("no parts for %s" % args.seed_tag)
    rows = {}
    for p in parts:
        with open(p, newline="") as f:
            for row in csv.reader(f):
                if not row or row[0] == "ligand":
                    continue
                lig, rec = row[0], row[1]
                key = (lig, rec)
                # prefer numeric rows over error rows on dup
                if key in rows and rows[key][2] and not row[2]:
                    continue
                rows[key] = row
    out = os.path.join(args.dir, "%s_panel.csv" % args.seed_tag)
    stats = {}
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ligand", "receptor", "dock_e", "score", "minimize"])
        for (lig, rec) in sorted(rows):
            w.writerow(rows[(lig, rec)])
            r = rows[(lig, rec)]
            ok = bool(r[2])
            s = stats.setdefault(rec, {"rows": 0, "ok": 0})
            s["rows"] += 1
            s["ok"] += int(ok)
    ligs = {lig for (lig, _) in rows}
    complete = {lig for lig in ligs
                if all((lig, rec) in rows and rows[(lig, rec)][2]
                       for rec in FAMILIES)}
    print("merged -> %s" % out)
    for rec in FAMILIES:
        s = stats.get(rec, {"rows": 0, "ok": 0})
        print("  %s rows=%d ok=%d" % (rec, s["rows"], s["ok"]))
    print("  ligands=%d complete_panels=%d (%.1f%%)"
          % (len(ligs), len(complete),
             100.0 * len(complete) / max(1, len(ligs))))
    mf = os.path.join(args.dir, "%s_manifest.json" % args.seed_tag)
    if os.path.exists(mf):
        with open(mf) as f:
            meta = json.load(f)
        meta["merge"] = {"rows": sum(s["rows"] for s in stats.values()),
                         "ligands": len(ligs),
                         "complete_panels": len(complete),
                         "date": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(mf, "w") as f:
            json.dump(meta, f, indent=1)
    print("=== BS_MERGE_%s_EXIT 0 ===" % args.seed_tag)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dock")
    d.add_argument("--sdf-root", required=True)
    d.add_argument("--glob", required=True,
                   help="glob relative to sdf-root, e.g. 's2021/*.sdf'")
    d.add_argument("--out-dir", required=True)
    d.add_argument("--model", required=True)
    d.add_argument("--seed-tag", required=True, help="e.g. s2021")
    d.add_argument("--source-note", default="")
    d.add_argument("--pocket-regex", default=r"pocket(\d+)_s\d+\.sdf$")
    d.add_argument("--per-pocket", type=int, default=100)
    d.add_argument("--limit", type=int, default=3000)
    d.add_argument("--receptor", required=True, choices=list(FAMILIES))
    d.add_argument("--slice", type=int, default=0)
    d.add_argument("--nslices", type=int, default=1)
    d.add_argument("--tmpdir", default="/dev/shm/baseline_sel")
    d.add_argument("--exhaustiveness", type=int, default=4)
    d.add_argument("--n-poses", type=int, default=5)
    d.add_argument("--vina-cpu", type=int, default=1)

    m = sub.add_parser("merge")
    m.add_argument("--dir", required=True)
    m.add_argument("--seed-tag", required=True)

    args = ap.parse_args()
    sys.exit(cmd_dock(args) if args.cmd == "dock" else cmd_merge(args))


if __name__ == "__main__":
    main()
