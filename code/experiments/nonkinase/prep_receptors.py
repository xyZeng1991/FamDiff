#!/usr/bin/env python
# prep_receptors.py -- 从共晶 PDB 制备刚性受体 pdbqt
# 只保留 ATOM 记录（丢弃 HOH/CA 离子/配体 BEN,E20/NAG 糖基），altloc 只留 ' '/'A'，
# obabel -xr（gasteiger）出受体 pdbqt。幂等：已有合法 pdbqt 则跳过。
import os, subprocess

HOME = os.path.expanduser('~')
OB = os.environ.get('OBABEL_BIN', os.path.join(HOME, 'miniconda3/envs/molop/bin/obabel'))
BASE = os.path.join(HOME, 'famdiff_nonkinase')
os.makedirs(os.path.join(BASE, 'rec'), exist_ok=True)

for tag in ('1BTY', '1EVE'):
    src = os.path.join(BASE, tag + '.pdb')
    pdb = os.path.join(BASE, 'rec', 'rec_%s.pdb' % tag)
    out = os.path.join(BASE, 'rec', 'rec_%s.pdbqt' % tag)
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        print(tag, 'already prepared'); continue
    kept = []
    for line in open(src):
        if not line.startswith('ATOM'): continue
        if line[16] not in (' ', 'A'): continue
        kept.append(line)
    with open(pdb, 'w') as f: f.writelines(kept)
    r = subprocess.run([OB, pdb, '-O', out, '-xr'], capture_output=True, text=True)
    n = sum(1 for l in open(out) if l.startswith(('ATOM', 'HETATM')))
    print(tag, 'receptor atoms:', n, 'obabel rc:', r.returncode, r.stderr.strip()[:200])
    assert n > 1000, 'receptor pdbqt too small: %s' % tag
print('ALL RECEPTORS READY')
