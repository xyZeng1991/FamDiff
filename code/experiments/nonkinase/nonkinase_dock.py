#!/usr/bin/env python
# nonkinase_dock.py -- 非激酶特异性对照
# fd_label(B1) + armC(base reference 2022/2023) × {1BTY 胰蛋白酶, 1EVE 乙酰胆碱酯酶}
# 协议逐字沿用 dock_redock.py（ex=4 面板口径：obabel gasteiger → vina dock
# ex=4 n_poses=5 → best-pose score → optimize = minimize 列；最大片段清洁政策）。
# 盒子 = 共晶配体(BEN/E20)包围盒 + 每侧 4 A padding，下限 20 A（容纳生成分子尺寸，
# 与 FGFR 面板盒 16-23 A 同量级；盒子在 rec/manifest 中披露）。
import argparse, csv, glob, io, os, subprocess, time
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HOME = os.path.expanduser('~')
OBABEL = os.environ.get('OBABEL_BIN', os.path.join(HOME, 'miniconda3/envs/molop/bin/obabel'))
ROOT = os.path.join(HOME, 'famdiff_nonkinase')
RESULTS = os.path.join(ROOT, 'results')
REC = {
    '1BTY': os.path.join(ROOT, 'rec', 'rec_1BTY.pdbqt'),
    '1EVE': os.path.join(ROOT, 'rec', 'rec_1EVE.pdbqt'),
}
BOX = {  # 共晶配体中心；尺寸=配体范围+8A、下限 20A
    '1BTY': ((28.93, 14.84, 17.10), (20.0, 20.0, 20.0)),
    '1EVE': ((2.78, 64.38, 67.97), (20.0, 20.0, 20.0)),
}

def collect(sdf_root):
    jobs, n_fail = [], 0
    for sdf in sorted(glob.glob(os.path.join(sdf_root, 'pocket_*', 'mols.sdf'))):
        with open(sdf, 'rb') as f:
            for m in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False):
                if m is None: n_fail += 1; continue
                name = m.GetProp('_Name') if m.HasProp('_Name') else None
                if name is None: continue
                try:
                    frags = Chem.GetMolFrags(m)
                    if len(frags) > 1:
                        keep = max(frags, key=len)
                        em = Chem.RWMol(m)
                        for idx in sorted(set(range(m.GetNumAtoms())) - set(keep), reverse=True):
                            em.RemoveAtom(idx)
                        m = em.GetMol()
                    jobs.append((name, Chem.MolToMolBlock(m)))
                except Exception:
                    n_fail += 1
    return jobs, n_fail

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
    ap.add_argument('--arm', required=True)            # fd_label | armc22 | armc23（结果文件命名用）
    ap.add_argument('--receptor', required=True, choices=sorted(REC))
    ap.add_argument('--sdf-root', required=True)       # 含 pocket_*/mols.sdf 的目录
    ap.add_argument('--vina-cpu', type=int, default=1)
    args = ap.parse_args()
    for p in (OBABEL, REC[args.receptor]):
        if not (os.path.isfile(p) and os.access(p, os.R_OK)):
            raise SystemExit('FATAL missing: %s' % p)
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, '%s_%s.csv' % (args.arm, args.receptor))
    tag = '[nonkinase %s %s]' % (args.arm, args.receptor)
    from vina import Vina
    tmp = os.path.join(ROOT, 'tmp', '%s_%s_%d' % (args.arm, args.receptor, os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    v = Vina(sf_name='vina', cpu=args.vina_cpu, verbosity=0)
    v.set_receptor(rigid_pdbqt_filename=REC[args.receptor])
    v.compute_vina_maps(center=BOX[args.receptor][0], box_size=BOX[args.receptor][1])
    done = set()
    if os.path.exists(out):
        with open(out, newline='') as f:
            for row in csv.DictReader(f):
                if row.get('ligand'): done.add(row['ligand'])
    jobs, n_fail = collect(args.sdf_root)
    todo = [(n, mb) for n, mb in jobs if n not in done]
    print('%s jobs=%d done=%d todo=%d sdf_fail=%d box=%s' %
          (tag, len(jobs), len(done), len(todo), n_fail, BOX[args.receptor]), flush=True)
    buf = io.StringIO(); w = csv.writer(buf)
    n_ok = n_err = 0; t0 = time.time()
    for i, (name, mb) in enumerate(todo):
        row = dock_one(v, args.receptor, name, mb, tmp)
        w.writerow(row)
        if row[3]: n_ok += 1
        else: n_err += 1
        if i % 50 == 49 or i == len(todo) - 1:
            with open(out, 'a', newline='') as f:
                if f.tell() == 0:
                    f.write('ligand,receptor,dock_e,score,minimize\n')
                f.write(buf.getvalue()); buf = io.StringIO(); w = csv.writer(buf)
            rate = (i + 1) / (time.time() - t0)
            print('%s %d/%d ok=%d err=%d %.1f/h eta=%.1fh' %
                  (tag, i + 1, len(todo), n_ok, n_err, rate * 3600,
                   (len(todo) - i - 1) / rate / 3600 if rate else -1), flush=True)
    print('%s COMPLETE ok=%d err=%d' % (tag, n_ok, n_err), flush=True)

if __name__ == '__main__':
    main()
