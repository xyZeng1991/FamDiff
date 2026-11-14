#!/usr/bin/env python
# baseline_kde_dock.py -- 基线分子面板协议重对接（KDE 图数据）
# p2mol/flowr/diffsbdd 各 1500 子采样 × FGFR2，协议=面板冻结（rec 归档 + BOX + ex=4 minimize）。
import argparse, csv, glob, io, os, subprocess, time
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HOME = os.path.expanduser('~')
OBABEL = os.environ.get('OBABEL_BIN', os.path.join(HOME, 'miniconda3/envs/molop/bin/obabel'))
ROOT = os.path.join(HOME, 'famdiff_nonkinase')
REC = './archive/cluster_sync_2026-09-17/data/sanity_gen/dock/rec/rec_FGFR2.pdbqt'
BOX = ([21.55, 38.4, 18.25], [17.5, 20.9, 13.8])

def collect(root):
    jobs = []
    for sdf in sorted(glob.glob(os.path.join(root, 'pocket_*', 'mols.sdf'))):
        with open(sdf, 'rb') as f:
            for m in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False):
                if m is not None and m.HasProp('_Name'):
                    jobs.append((m.GetProp('_Name'), Chem.MolToMolBlock(m)))
    return jobs

def dock_one(v, name, molblock, tmp):
    tag = '%s_%d' % (name, os.getpid())
    sdf, pq, pose = (os.path.join(tmp, tag + e) for e in ('.sdf', '.pdbqt', '_pose.pdbqt'))
    try:
        with open(sdf, 'w') as f: f.write(molblock)
        r = subprocess.run([OBABEL, '-isdf', sdf, '-opdbqt', '-O', pq,
                            '--partialcharge', 'gasteiger'],
                           capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or not (os.path.exists(pq) and os.path.getsize(pq) > 0):
            return (name, '', '', 'obabel_fail')
        v.set_ligand_from_file(pq)
        try: v.dock(exhaustiveness=4, n_poses=5)
        except TypeError: v.dock()
        de = float(v.energies(n_poses=1)[0][0])
        try: v.write_pose(pose, overwrite=True)
        except TypeError: v.write_pose(pose)
        v.set_ligand_from_file(pose)
        sc = float(v.score()[0]); mn = float(v.optimize()[0])
        return (name, '%.3f' % de, '%.3f' % sc, '%.3f' % mn)
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt): raise
        return (name, '', '', 'err:%s' % type(e).__name__)
    finally:
        for f in (sdf, pq, pose):
            try: os.remove(f)
            except OSError: pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--sdf-root', required=True)
    args = ap.parse_args()
    from vina import Vina
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    tmp = os.path.join(ROOT, 'tmp', 'bk_%s_%d' % (args.arm, os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    out = os.path.join(ROOT, 'results', 'baseline_kde_%s_FGFR2.csv' % args.arm)
    v = Vina(sf_name='vina', cpu=1, verbosity=0)
    v.set_receptor(rigid_pdbqt_filename=REC)
    v.compute_vina_maps(center=BOX[0], box_size=BOX[1])
    done = set()
    if os.path.exists(out):
        for row in csv.DictReader(open(out)):
            if row.get('ligand'): done.add(row['ligand'])
    jobs = collect(args.sdf_root)
    todo = [(n, mb) for n, mb in jobs if n not in done]
    print('[bk %s] jobs=%d todo=%d' % (args.arm, len(jobs), len(todo)), flush=True)
    buf = io.StringIO(); w = csv.writer(buf)
    for i, (name, mb) in enumerate(todo):
        row = dock_one(v, name, mb, tmp)
        w.writerow(row)
        if i % 50 == 49 or i == len(todo) - 1:
            with open(out, 'a', newline='') as f:
                if f.tell() == 0:
                    f.write('ligand,dock_e,score,minimize\n')
                f.write(buf.getvalue()); buf = io.StringIO(); w = csv.writer(buf)
            print('[bk %s] %d/%d' % (args.arm, i + 1, len(todo)), flush=True)
    print('[bk %s] COMPLETE' % args.arm, flush=True)

if __name__ == '__main__':
    main()
