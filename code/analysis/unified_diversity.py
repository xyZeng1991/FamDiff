#!/usr/bin/env python
"""unified_diversity.py -- R6 precondition 4b: one frozen diversity definition across all baselines.
Definition (frozen): per-pocket pairwise Morgan(r=2,2048bit) Tanimoto SIMILARITY mean,
diversity = 1 - sim, capped 500 mols/pocket, global = mean of pocket values.
Usage: python unified_diversity.py <workdir_with_extracted_sets>
"""
import json, os, sys, glob, tarfile, tempfile
from collections import defaultdict
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')

ARC = r'data/g2_deliverables'
SETS = [
    ('FLOWR', 's2021', os.path.join(ARC, 'tars', '00_flowr_sdf_s2021.tar.gz'), 'prefix'),
    ('FLOWR', 's2022', os.path.join(ARC, 'tars', '01_flowr_sdf_s2022.tar.gz'), 'prefix'),
    ('FLOWR', 's2023', os.path.join(ARC, 'tars', '02_flowr_sdf_s2023.tar.gz'), 'prefix'),
    ('P2MOL', 's2021', os.path.join(ARC, 'tars', '03_p2mol_sdf_s2021.tar.gz'), 'iddir'),
    ('P2MOL', 's2023', os.path.join(ARC, 'tars', '00_p2mol_sdf_s2023.tar.gz'), 'iddir'),
    ('DiffSBDD', 's2021', os.path.join(ARC, 'g2_transfer_pickup', 'diffsbdd_mollib_3seed.tar.gz'), 'seedprefix'),
    ('DiffSBDD', 's2022', os.path.join(ARC, 'g2_transfer_pickup', 'diffsbdd_mollib_3seed.tar.gz'), 'seedprefix'),
    ('DiffSBDD', 's2023', os.path.join(ARC, 'g2_transfer_pickup', 'diffsbdd_mollib_3seed.tar.gz'), 'seedprefix'),
    ('MolCRAFT', 'na', os.path.join(ARC, 'g2_transfer_pickup', 'molcraft_mollib.tar.gz'), 'parentdir'),
]

def pocket_of(path, mode, seed):
    b = os.path.basename(path)
    if mode == 'prefix':
        return b.rsplit('_s', 1)[0] if '_s' in b else b.split('.')[0]
    if mode == 'seedprefix':
        parts = path.replace('\\', '/').split('/')
        if parts[0] != seed: return None
        return b.rsplit('_s', 1)[0] if '_s' in b else b.split('.')[0]
    if mode == 'iddir':
        for p in path.replace('\\', '/').split('/'):
            if p.startswith('id_'): return p
        return None
    if mode == 'parentdir':
        return os.path.basename(os.path.dirname(path))
    return None

def div_of_sdfs(files):
    mols = []
    for f in files:
        m = Chem.MolFromMolFile(f, sanitize=False)
        if m is None: continue
        try: Chem.SanitizeMol(m)
        except Exception: continue
        mols.append(m)
    if len(mols) < 2: return None, len(mols)
    mols = mols[:500]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
    sims = []
    for a in range(len(fps)):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[a], fps[a + 1:]))
    return float(1.0 - np.mean(sims)), len(mols)

def main():
    out = []
    tmp = tempfile.mkdtemp(prefix='unidiv_')
    cache = {}
    for line, seed, tar, mode in SETS:
        if tar not in cache:
            d = os.path.join(tmp, os.path.basename(tar).replace('.tar.gz', ''))
            os.makedirs(d, exist_ok=True)
            with tarfile.open(tar) as t: t.extractall(d)
            cache[tar] = d
        root = cache[tar]
        groups = defaultdict(list)
        for p in glob.glob(os.path.join(root, '**', '*.sdf'), recursive=True):
            pk = pocket_of(os.path.relpath(p, root), mode, seed)
            if pk: groups[pk].append(p)
        divs = []; nmol = 0
        for pk, files in groups.items():
            dv, n = div_of_sdfs(files)
            if dv is not None: divs.append(dv)
            nmol += n
        g = float(np.mean(divs)) if divs else None
        rec = {'line': line, 'seed': seed, 'n_pockets': len(divs), 'n_mols': nmol,
               'diversity_unified': round(g, 4) if g is not None else None}
        out.append(rec)
        print(rec, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'unified_diversity_result.json'), 'w'), indent=1)
    print('DONE')

if __name__ == '__main__':
    main()
