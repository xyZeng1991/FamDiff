#!/usr/bin/env python
# vinardo_dock.py -- 第二打分函数稳健性（vinardo）
# fd_label vs armC22 × FGFR2（+参考药单文件），协议同面板，sf=vinardo。
# 稳健性判读=排序/差值保持（vinardo 绝对分与 vina 不同标，只比序）。
import argparse, csv, glob, io, os, subprocess, time
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HOME = os.path.expanduser('~')
OBABEL = os.environ.get('OBABEL_BIN', os.path.join(HOME, 'miniconda3/envs/molop/bin/obabel'))
ROOT = os.path.join(HOME, 'famdiff_nonkinase')
RESULTS = os.path.join(ROOT, 'results')
REC = {r: './archive/cluster_sync_2026-09-17/data/sanity_gen/dock/rec/rec_%s.pdbqt' % r
       for r in ('FGFR1', 'FGFR2', 'FGFR3', 'FGFR4')}
BOX = {
    'FGFR1': ([85.51, 1.53, 9.81], [16.1, 12.0, 16.7]),
    'FGFR2': ([21.55, 38.4, 18.25], [17.5, 20.9, 13.8]),
    'FGFR3': ([27.55, 3.62, 35.82], [15.8, 19.0, 23.4]),
    'FGFR4': ([18.32, -18.88, 9.64], [17.4, 21.6, 12.2]),
}

def collect(sdf_root=None, sdf_file=None, limit=0):
    jobs = []
    if sdf_file:
        for m in Chem.SDMolSupplier(sdf_file, removeHs=False, sanitize=False):
            if m is not None and m.HasProp('_Name'):
                jobs.append((m.GetProp('_Name'), Chem.MolToMolBlock(m)))
    else:
        for sdf in sorted(glob.glob(os.path.join(sdf_root, 'pocket_*', 'mols.sdf'))):
            with open(sdf, 'rb') as f:
                for m in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False):
                    if m is not None and m.HasProp('_Name'):
                        jobs.append((m.GetProp('_Name'), Chem.MolToMolBlock(m)))
    if limit:
        jobs = jobs[:limit]
    return jobs

def dock_one(v, rec, name, molblock, tmp):
    tag = '%s_%s_%d' % (rec, name, os.getpid())
    sdf, pq, pose = (os.path.join(tmp, tag + e) for e in ('.sdf', '.pdbqt', '_pose.pdbqt'))
    try:
        with open(sdf, 'w') as f: f.write(molblock)
        r = subprocess.run([OBABEL, '-isdf', sdf, '-opdbqt', '-O', pq,
                            '--partialcharge', 'gasteiger'],
                           capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or not (os.path.exists(pq) and os.path.getsize(pq) > 0):
            return (name, rec, '', '', 'obabel_fail')
        v.set_ligand_from_file(pq)
        try: v.dock(exhaustiveness=4, n_poses=5)
        except TypeError: v.dock()
        de = float(v.energies(n_poses=1)[0][0])
        try: v.write_pose(pose, overwrite=True)
        except TypeError: v.write_pose(pose)
        v.set_ligand_from_file(pose)
        sc = float(v.score()[0]); mn = float(v.optimize()[0])
        return (name, rec, '%.3f' % de, '%.3f' % sc, '%.3f' % mn)
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt): raise
        return (name, rec, '', '', 'err:%s' % type(e).__name__)
    finally:
        for f in (sdf, pq, pose):
            try: os.remove(f)
            except OSError: pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--receptor', required=True, choices=sorted(REC))
    ap.add_argument('--sdf-root')
    ap.add_argument('--sdf-file')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    from vina import Vina
    os.makedirs(RESULTS, exist_ok=True)
    tmp = os.path.join(ROOT, 'tmp', 'vin_%s_%s_%d' % (args.arm, args.receptor, os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    out = os.path.join(RESULTS, 'vinardo_%s_%s.csv' % (args.arm, args.receptor))
    v = Vina(sf_name='vinardo', cpu=1, verbosity=0)
    v.set_receptor(rigid_pdbqt_filename=REC[args.receptor])
    v.compute_vina_maps(center=BOX[args.receptor][0], box_size=BOX[args.receptor][1])
    done = set()
    if os.path.exists(out):
        with open(out, newline='') as f:
            for row in csv.DictReader(f):
                if row.get('ligand'): done.add(row['ligand'])
    jobs = collect(args.sdf_root, args.sdf_file, args.limit)
    todo = [(n, mb) for n, mb in jobs if n not in done]
    print('[vinardo %s %s] jobs=%d todo=%d' % (args.arm, args.receptor, len(jobs), len(todo)), flush=True)
    buf = io.StringIO(); w = csv.writer(buf)
    n_ok = 0
    for i, (name, mb) in enumerate(todo):
        row = dock_one(v, args.receptor, name, mb, tmp)
        w.writerow(row)
        if row[3]: n_ok += 1
        if i % 50 == 49 or i == len(todo) - 1:
            with open(out, 'a', newline='') as f:
                if f.tell() == 0:
                    f.write('ligand,receptor,dock_e,score,minimize\n')
                f.write(buf.getvalue()); buf = io.StringIO(); w = csv.writer(buf)
            print('[vinardo %s %s] %d/%d ok=%d' % (args.arm, args.receptor, i + 1, len(todo), n_ok), flush=True)
    print('[vinardo %s %s] COMPLETE ok=%d' % (args.arm, args.receptor, n_ok), flush=True)

if __name__ == '__main__':
    main()
