#!/usr/bin/env python
# refdrug_dock.py -- 已上市/在研 FGFR 抑制剂参考线
# 4 药(pemigatinib/erdafitinib/futibatinib/lirafugratinib) × FGFR1-4，
# 协议=面板口径逐字（受体=集群归档 rec_FGFR*，盒=冻结 BOX，ex=4 n_poses=5，
# best-pose score→optimize=minimize 列）。几分钟即完。
import csv, os, subprocess, time
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HOME = os.path.expanduser('~')
OBABEL = os.environ.get('OBABEL_BIN', os.path.join(HOME, 'miniconda3/envs/molop/bin/obabel'))
ROOT = os.path.join(HOME, 'famdiff_refdrug')
REC = {r: './archive/cluster_sync_2026-09-17/data/sanity_gen/dock/rec/rec_%s.pdbqt' % r
       for r in ('FGFR1', 'FGFR2', 'FGFR3', 'FGFR4')}
BOX = {  # baseline_sel_dock.py 冻结盒（逐字）
    'FGFR1': ([85.51, 1.53, 9.81], [16.1, 12.0, 16.7]),
    'FGFR2': ([21.55, 38.4, 18.25], [17.5, 20.9, 13.8]),
    'FGFR3': ([27.55, 3.62, 35.82], [15.8, 19.0, 23.4]),
    'FGFR4': ([18.32, -18.88, 9.64], [17.4, 21.6, 12.2]),
}

def main():
    from vina import Vina
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    mols = [m for m in Chem.SDMolSupplier(os.path.join(ROOT, 'refdrugs.sdf'), removeHs=False) if m]
    assert len(mols) == 4, 'expect 4 ligands, got %d' % len(mols)
    print('ligands:', [m.GetProp('_Name') for m in mols], flush=True)
    for rec, recpath in REC.items():
        out = os.path.join(ROOT, 'results', 'refdrug_%s.csv' % rec)
        v = Vina(sf_name='vina', cpu=2, verbosity=0)
        v.set_receptor(rigid_pdbqt_filename=recpath)
        v.compute_vina_maps(center=BOX[rec][0], box_size=BOX[rec][1])
        with open(out, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['ligand', 'receptor', 'dock_e', 'score', 'minimize'])
            for m in mols:
                name = m.GetProp('_Name')
                tag = '%s_%s_%d' % (rec, name, os.getpid())
                sdf, pq, pose = (os.path.join(ROOT, tag + e) for e in ('.sdf', '.pdbqt', '_pose.pdbqt'))
                try:
                    with open(sdf, 'w') as fh: fh.write(Chem.MolToMolBlock(m))
                    r = subprocess.run([OBABEL, '-isdf', sdf, '-opdbqt', '-O', pq,
                                        '--partialcharge', 'gasteiger'],
                                       capture_output=True, text=True, timeout=180)
                    assert r.returncode == 0 and os.path.getsize(pq) > 0, 'obabel fail'
                    v.set_ligand_from_file(pq)
                    try: v.dock(exhaustiveness=4, n_poses=5)
                    except TypeError: v.dock()
                    de = float(v.energies(n_poses=1)[0][0])
                    try: v.write_pose(pose, overwrite=True)
                    except TypeError: v.write_pose(pose)
                    v.set_ligand_from_file(pose)
                    sc = float(v.score()[0]); mn = float(v.optimize()[0])
                    w.writerow([name, rec, '%.3f' % de, '%.3f' % sc, '%.3f' % mn])
                    print('%s %s dock_e=%.3f minimize=%.3f' % (name, rec, de, mn), flush=True)
                except BaseException as e:
                    w.writerow([name, rec, '', '', 'err:%s' % type(e).__name__])
                finally:
                    for p in (sdf, pq, pose):
                        try: os.remove(p)
                        except OSError: pass
    open(os.path.join(ROOT, 'DONE.txt'), 'w').write(time.strftime('%F %T'))
    print('REFDRUG DONE', flush=True)

if __name__ == '__main__':
    main()
