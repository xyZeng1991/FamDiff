#!/usr/bin/env python3
"""组装 KDE 主基准图数据：全模型逐分子 Vina(FGFR2 minimize) + QED/SA/MW/cLogP。
基线性质从 G2 dock CSV 的 SMILES 列补算（全行含失败行）；我方从 SDF。
身份验证：无名牌号组的 FGFR2 minimize 均值须对上 bench 里 MolCRAFT=-7.440。"""
import sys, os, csv, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_helpers'))
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors
from rdkit.Chem.QED import qed
from sascorer import calculateScore
RDLogger.DisableLog('rdApp.*')

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repository root; data at ROOT/'data'
G2 = os.path.join(ROOT, 'data', 'g2_deliverables')

def g2(name):
    return os.path.join(G2, name)

def read_dock(paths, all_rows_for_props=True):
    """returns (vina_list, smiles_list_all)"""
    vinas, smis_all = [], []
    for p in paths:
        for r in csv.DictReader(open(p)):
            s = r.get('smiles')
            if all_rows_for_props and s:
                smis_all.append(s)
            if r.get('status', 'ok') != 'ok':
                continue
            try:
                v = float(r['minimize'])
            except (ValueError, TypeError):
                continue
            if -15 <= v < 0:
                vinas.append(v)
    return vinas, smis_all

CAND = {
    'p2mol': ['00_p2mol_dock_s2023_v2.csv', '07_p2mol_dock_s2021_v2.csv'],
    'flowr': ['04_flowr_dock_s2021_v2.csv', '05_flowr_dock_s2022_v2.csv', '06_flowr_dock_s2023_v2.csv'],
    'targetdiff': ['00_targetdiff_dock_final_s2021_v2.csv', '01_targetdiff_dock_final_s2022_v2.csv', '02_targetdiff_dock_final_s2023_v2.csv'],
    'shards_09_14': ['09_dock_2021_v2_sh0.csv', '10_dock_2021_v2_sh1.csv', '11_dock_2022_v2_sh0.csv',
                     '12_dock_2022_v2_sh1.csv', '13_dock_2023_v2_sh0.csv', '14_dock_2023_v2_sh1.csv'],
    'unnamed_00final': ['00_dock_final_s2023_v2.csv'],
    'diffsbdd': [os.path.join(ROOT, 'data', 'nonkinase_ctrl', 'results', 'baseline_kde_diffsbdd_FGFR2.csv')],
}
means = {}
for k, fl in CAND.items():
    v, s = read_dock([g2(f) if not f.startswith('/') else f for f in fl])
    means[k] = (sum(v) / len(v) if v else None, len(v), len(s))
    print(f"{k:18s} vina_mean={means[k][0]} n_vina={means[k][1]} n_smiles={means[k][2]}")
print("NOTE: g2 v2 dock CSVs are G2-era protocol (NOT panel); baseline vina discarded here,")
print("      baseline panel-protocol Vina scores come from the baseline re-docking run (baseline_kde job).")

def props_from_smiles(smis, tag):
    out = {'qed': [], 'sa': [], 'mw': [], 'clogp': []}
    bad = 0
    for smi in smis:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            bad += 1
            continue
        if m.GetNumHeavyAtoms() < 8:   # 面板协议有效性门（Table 3 脚注同款）
            bad += 1
            continue
        out['qed'].append(round(qed(m), 4))
        out['sa'].append(round(calculateScore(m), 3))
        out['mw'].append(round(Descriptors.MolWt(m), 1))
        out['clogp'].append(round(Crippen.MolLogP(m), 3))
    print(f"[props] {tag}: {len(out['qed'])} ok / {bad} bad")
    return out

DATA = {}
for k in ('p2mol', 'flowr', 'targetdiff', 'shards_09_14', 'diffsbdd'):
    v, s = read_dock([g2(f) if not f.startswith('/') else f for f in CAND[k]])
    name = 'diffsbdd' if k in ('shards_09_14', 'diffsbdd') else k
    DATA.setdefault(name, {'vina': []})
    DATA[name].update(props_from_smiles(s, name))

# 我方：Vina 从 CSV，性质从 SDF
def our_vina(paths):
    out = []
    for p in paths:
        for r in csv.DictReader(open(p)):
            try:
                v = float(r['minimize'])
            except (ValueError, TypeError):
                continue
            if -15 <= v < 0:
                out.append(round(v, 3))
    return out

def props_from_sdf(root):
    smis = []
    for sdf in sorted(glob.glob(root + '/**/mols.sdf', recursive=True)):
        for m in Chem.SDMolSupplier(sdf, removeHs=False, sanitize=True):
            if m is not None:
                smis.append(Chem.MolToSmiles(Chem.RemoveHs(m)))
    return props_from_smiles(smis, root.rsplit('/', 1)[-1])

OURS = {
    'famdiff_label': (f'{ROOT}/data/redock/fd_label_FGFR2.csv', f'{ROOT}/data/b1/normal'),
    'famdiff_ctx': (f'{ROOT}/data/redock/fd_ctx_FGFR2.csv', f'{ROOT}/data/gen_archive/sanity_gen_v3/normal'),
    'famdiff_film': (f'{ROOT}/data/redock/fd_film_FGFR2.csv', f'{ROOT}/data/gen_archive/sanity_gen_v2/normal'),
    'famdiff_add': (f'{ROOT}/data/redock/fd_add_FGFR2.csv', f'{ROOT}/data/gen_archive/sanity_gen/normal'),
    'base': (None, f'{ROOT}/data/gen_archive/armC_sel_2022/round1'),
}
for name, (vpath, sroot) in OURS.items():
    if name == 'base':
        v = our_vina(glob.glob(f'{ROOT}/data/gen_archive/armC_sel_2022/dock/parts/r1_FGFR2_*.csv') +
                     glob.glob(f'{ROOT}/data/gen_archive/armC_sel_2023/dock/parts/r1_FGFR2_*.csv'))
    else:
        v = our_vina([vpath])
    DATA[name] = {'vina': v, **props_from_sdf(sroot)}
    print(f"{name:15s} vina n={len(v)} mean={sum(v)/len(v):.3f}")

out = f'{ROOT}/code/figures/data/kde_data.json'
json.dump(DATA, open(out, 'w'))
sz = os.path.getsize(out) // 1024
print('saved', out, f'{sz} KB')
