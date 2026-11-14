#!/usr/bin/env python
# dock_seq.py -- B 实验（famdiff_b）对接分片
#
# 仅三处改动（2026-10-27）：① SDF_ROOT/TMP_DIR 默认为工作目录 famdiff_b；② --group
# 去掉 choices 限制（B 实验只用 normal）；③ 其余（受体 pdbqt、盒参数、obabel、
# vina 协议 exhaustiveness=4 n_poses=5、CSV schema、断点续跑、attempts 黑名单、
#
# 协议（M2.2 冻结生产口径，与 day_c / 集群 calib_dock.py / sanity_dock_seq.py 同义）：
#   obabel -isdf -opdbqt --partialcharge gasteiger → Vina(cpu=2) →
#   dock(exhaustiveness=4, n_poses=5) → energies(n_poses=1)[0][0]=dock_e →
#   write_pose → set_ligand_from_file(pose) → score()[0]=score → optimize()[0]=minimize
# CSV schema: ligand,receptor,dock_e,score,minimize
#
# 用法：
#   python famdiff_b/dock_seq.py --group normal --receptor FGFR1 \
#       --sdf-root ~/famdiff_b --out famdiff_b/dock/normal_FGFR1.csv

import argparse
import csv
import glob
import os
import subprocess
import time

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HOME = os.path.expanduser('~')
OBABEL = os.environ.get('OBABEL_BIN', os.path.join(HOME, 'g5/b1/envs/dock/bin/obabel'))
SDF_ROOT = 'famdiff_b'
DOCK_DIR = os.path.join(SDF_ROOT, 'dock')
TMP_DIR = os.path.join('famdiff_b', 'tmp/dock')

REC_PDBQT = {r: os.path.join(HOME, 'g5/rec/%s.pdbqt' % r)
             for r in ('FGFR1', 'FGFR2', 'FGFR3', 'FGFR4')}

# calib-frozen 盒参数（day_c_dock_seq.py BOX 逐值拷贝）
BOX = {
    'FGFR1': ([85.51, 1.53, 9.81], [16.1, 12.0, 16.7]),
    'FGFR2': ([21.55, 38.4, 18.25], [17.5, 20.9, 13.8]),
    'FGFR3': ([27.55, 3.62, 35.82], [15.8, 19.0, 23.4]),
    'FGFR4': ([18.32, -18.88, 9.64], [17.4, 21.6, 12.2]),
}


def collect(group, root):
    """读该组全部口袋 SDF → [(ligand_name, molblock)]（顺序稳定，断点续跑友好）。"""
    jobs = []
    n_fail = 0
    for sdf in sorted(glob.glob(os.path.join(root, group, 'pocket_*', 'mols.sdf'))):
        with open(sdf, 'rb') as f:
            for m in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False):
                if m is None:
                    n_fail += 1
                    continue
                name = m.GetProp('_Name') if m.HasProp('_Name') else None
                if name is None:
                    continue
                jobs.append((name, Chem.MolToMolBlock(m)))
    return jobs, n_fail


def dock_one(v, name, molblock, tgt, tmp):
    """单分子 dock（M2.2 冻结协议；任何失败 → 带 status 的空行，不中断进程）。"""
    tag = '%s_%s_%d' % (tgt, name, os.getpid())
    sdf = os.path.join(tmp, tag + '.sdf')
    pq = os.path.join(tmp, tag + '.pdbqt')
    pose = os.path.join(tmp, 'pose_' + tag + '.pdbqt')
    try:
        with open(sdf, 'w') as f:
            f.write(molblock)
        r = subprocess.run([OBABEL, '-isdf', sdf, '-opdbqt', '-O', pq,
                            '--partialcharge', 'gasteiger'],
                           capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            return (name, tgt, '', '', 'obabel_fail')
        v.set_ligand_from_file(pq)
        try:
            v.dock(exhaustiveness=4, n_poses=5)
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
        return (name, tgt, '%.3f' % de, '%.3f' % sc, '%.3f' % mn)
    except Exception as e:
        return (name, tgt, '', '', 'err:%s' % type(e).__name__)
    finally:
        for f in (sdf, pq, pose):
            try:
                os.remove(f)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser(description='B 实验单进程顺序对接分片（禁 pool；day_c 协议逐字）')
    ap.add_argument('--group', default='normal')
    ap.add_argument('--receptor', required=True,
                    choices=['FGFR1', 'FGFR2', 'FGFR3', 'FGFR4'])
    ap.add_argument('--sdf-root', default=SDF_ROOT)
    ap.add_argument('--out', required=True, help='输出 CSV（Ligand×1 受体）')
    ap.add_argument('--vina-cpu', type=int, default=2)
    ap.add_argument('--tmpdir', default=TMP_DIR)
    ap.add_argument('--max-attempts', type=int, default=2,
                    help='同一分子尝试次数上限，超出写 seq_timeout 黑名单行')
    args = ap.parse_args()

    for label, path in (('obabel', OBABEL), ('receptor_pdbqt', REC_PDBQT[args.receptor])):
        if not (os.path.isfile(path) and os.access(path, os.X_OK if label == 'obabel' else os.R_OK)):
            raise SystemExit('FATAL: %s 不可用: %s' % (label, path))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(args.tmpdir, exist_ok=True)
    attf = args.out + '.attempts'
    tag = '[seq %s/%s]' % (args.group, args.receptor)

    box = BOX[args.receptor]
    print('%s box ctr=%s size=%s' % (tag, box[0], box[1]), flush=True)

    from vina import Vina
    tmp = os.path.join(args.tmpdir, 'seq_%s_%s_%d' %
                       (args.group, args.receptor, os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    v = Vina(sf_name='vina', cpu=args.vina_cpu, verbosity=0)
    v.set_receptor(rigid_pdbqt_filename=REC_PDBQT[args.receptor])
    v.compute_vina_maps(center=box[0], box_size=box[1])

    done = set()
    if os.path.exists(args.out) and os.path.getsize(args.out) > 0:
        with open(args.out, newline='') as f:
            for row in csv.DictReader(f):
                if row.get('ligand'):
                    done.add(row['ligand'])
    attempts = {}
    if os.path.exists(attf):
        with open(attf) as f:
            for line in f:
                line = line.strip()
                if line:
                    attempts[line] = attempts.get(line, 0) + 1

    jobs, n_fail = collect(args.group, args.sdf_root)
    todo = [(n, mb) for n, mb in jobs if n not in done]
    print('%s total=%d done=%d todo=%d unreadable_sdf_records=%d' %
          (tag, len(jobs), len(done), len(todo), n_fail), flush=True)
    if not jobs:
        raise SystemExit('FATAL: %s/%s 下没有任何 SDF（先跑 generate 段）'
                         % (args.sdf_root, args.group))

    need_header = not (os.path.exists(args.out) and os.path.getsize(args.out) > 0)
    outf = open(args.out, 'a', newline='')
    w = csv.writer(outf)
    if need_header:
        w.writerow(['ligand', 'receptor', 'dock_e', 'score', 'minimize'])
        outf.flush()

    t0 = time.time()
    n = 0
    for name, molblock in todo:
        with open(attf, 'a') as f:
            f.write(name + '\n')
        row = dock_one(v, name, molblock, args.receptor, tmp)
        w.writerow(row)
        outf.flush()
        n += 1
        if n % 10 == 0:
            el = time.time() - t0
            print('%s %d/%d elapsed=%.0fs rate=%.3f/s eta=%.0fmin' %
                  (tag, n, len(todo), el, n / el, (len(todo) - n) / max(n / el, 1e-9) / 60),
                  flush=True)
    outf.close()
    n_ok = sum(1 for r in csv.reader(open(args.out)) if len(r) >= 5 and r[3] != '')
    print('=== SEQ_DONE %s/%s rows_ok=%d/%d elapsed=%.0fs ===' %
          (args.group, args.receptor, n_ok, len(jobs), time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
