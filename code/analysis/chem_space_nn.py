#!/usr/bin/env python3
"""Chemistry-level evidence axis (docking-independent):
1) Nearest-neighbor ECFP4 Tanimoto of generated molecules to 8,308 known FGFR-family
   ligands (ChEMBL, C1 database) — does family conditioning move the generated
   distribution toward known family chemotypes?
2) Enrichment of canonical type-I hinge-binding azine motifs (aminopyrimidine-like,
   quinazoline, indazole, aminopyridine, pyrazolo-pyrimidine) per arm.
Key contrast: FamDiff-label vs unconditioned base reference (same backbone/data,
only conditioning differs). Sanity anchors: 4 reference drugs.
"""
import csv, glob, json, sys, time

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
RDLogger.DisableLog('rdApp.*')

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repository root; data at ROOT/'data'
DB = os.path.join(ROOT, 'data', 'chembl_smiles.csv')
ARMS = {
    'famdiff_label_B1': f'{ROOT}/data/b1/normal',
    'famdiff_add_v1': f'{ROOT}/data/gen_archive/sanity_gen/normal',
    'famdiff_film_v2': f'{ROOT}/data/gen_archive/sanity_gen_v2/normal',
    'famdiff_ctx_v3': f'{ROOT}/data/gen_archive/sanity_gen_v3/normal',
    'base_seed2022': f'{ROOT}/data/gen_archive/armC_sel_2022/round1',
    'base_seed2023': f'{ROOT}/data/gen_archive/armC_sel_2023/round1',
}
DRUGS = {  # 参考药 sanity anchors
    'pemigatinib': 'CCN1C2=C3C=C(NC3=NC=C2CN(C1=O)C4=C(C(=CC(=C4F)OC)OC)F)CN5CCOCC5',
    'erdafitinib': 'CC(C)NCCN(C1=CC2=NC(=CN=C2C=C1)C3=CN(N=C3)C)C4=CC(=CC(=C4)OC)OC',
    'futibatinib': 'COC1=CC(=CC(=C1)C#CC2=NN(C3=NC=NC(=C23)N)C4CCN(C4)C(=O)C=C)OC',
    'lirafugratinib': 'CC1=NC(=NC=C1)OC2=C(C=C(C=C2)C3=C(N(C4=NC=NC(=C34)N)C)C5=CC=C(C=C5)NC(=O)C(=C)C)F',
}
MOTIFS = {
    'aminopyrimidine-like': 'Nc1ncncc1',      # 腺嘌呤 mimic 的氮杂环+环外氨基
    'quinazoline': 'c1ccc2ncncc2c1',          # EGFR/FGFR 4-氨基喹唑啉类母核
    'indazole': 'c1ccc2[nH]ncc2c1',
    'aminopyridine': 'Nc1ccccn1',
    'pyrazolopyrimidine': 'c1nn(c2ncncc12)',  # futibatinib 母核（有效性运行时校验）
}


def fp(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048), m


def arm_mols(root):
    out = []
    for sdf in sorted(glob.glob(root + '/**/mols.sdf', recursive=True)):
        supp = Chem.SDMolSupplier(sdf, removeHs=False, sanitize=True)
        for m in supp:
            if m is None:
                continue
            out.append(Chem.MolToSmiles(Chem.RemoveHs(m)))
    return out


def main():
    t0 = time.time()
    db_fp, db_mols = [], []
    for row in csv.DictReader(open(DB)):
        f, m = fp(row['canonical_smiles'])
        if f is not None:
            db_fp.append(f); db_mols.append(m)
    print(f'DB: {len(db_fp)} FGFR ligands, {time.time()-t0:.0f}s', flush=True)

    pats = {}
    for name, sma in MOTIFS.items():
        p = Chem.MolFromSmarts(sma)
        if p is None:
            print(f'[motif] INVALID SMARTS dropped: {name}'); continue
        pats[name] = p
    # sanity anchors: 参考药应命中 ≥1 motif
    for dname, smi in DRUGS.items():
        _, m = fp(smi)
        hits = [n for n, p in pats.items() if m and m.HasSubstructMatch(p)]
        print(f'[anchor] {dname}: motifs={hits}', flush=True)

    res = {}
    for arm, root in list(ARMS.items()) + [(d, None) for d in DRUGS]:
        t1 = time.time()
        smis = [DRUGS[arm]] if arm in DRUGS else arm_mols(root)
        nn, heavy, motif_n = [], [], {n: 0 for n in pats}
        anym = 0
        for smi in smis:
            f, m = fp(smi)
            if f is None or m is None:
                continue
            nn.append(max(DataStructs.BulkTanimotoSimilarity(f, db_fp)))
            heavy.append(m.GetNumHeavyAtoms())
            hits = [n for n, p in pats.items() if m.HasSubstructMatch(p)]
            for n in hits:
                motif_n[n] += 1
            if hits:
                anym += 1
        nn = np.array(nn)
        res[arm] = {
            'n': len(nn),
            'heavy_median': float(np.median(heavy)),
            'nn_median': float(np.median(nn)),
            'nn_iqr': [float(np.percentile(nn, 25)), float(np.percentile(nn, 75))],
            'nn_ge_0.45': float((nn >= 0.45).mean()),
            'nn_ge_0.55': float((nn >= 0.55).mean()),
            'motif_frac': {n: motif_n[n] / len(nn) for n in pats},
            'motif_any_frac': anym / len(nn),
        }
        print(f"{arm:20s} n={len(nn):5d} heavy={np.median(heavy):.1f} "
              f"NNmed={np.median(nn):.3f} IQR=[{np.percentile(nn,25):.3f},"
              f"{np.percentile(nn,75):.3f}] >=0.45:{(nn>=0.45).mean()*100:.1f}% "
              f"anyMotif={anym/len(nn)*100:.1f}% ({time.time()-t1:.0f}s)", flush=True)
        for n in pats:
            print(f"    {n:22s} {motif_n[n]/len(nn)*100:5.1f}%")

    out = f'{ROOT}/code/figures/data/chem_space_nn.json'
    json.dump({'date': time.strftime('%F %T'), 'db_n': len(db_fp), 'arms': res},
              open(out, 'w'), indent=1)
    print('saved', out)


if __name__ == '__main__':
    main()
