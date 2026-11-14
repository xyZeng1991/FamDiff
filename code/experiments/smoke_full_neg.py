#!/usr/bin/env python3
# Smoke test: full negative-pocket __getitem__ path
# 增量：NEG 数据已落位 → 走完整负口袋采样路径（F1×2 加权），
# 断言 family_idx 注入 + 负样本合法性（neg_member ∈ {F1,F4,F3}，锚=FGFR1/3/4 口袋）。
"""Negative-pocket smoke test:
A) vendor get_dataset(split=split_v4b1_g5_s20260921.pt) + 子集规模断言
B) TriplePocketDataset ctor（anno 表 fail-fast）+ 3 条完整 __getitem__
   （train[0] / train[-1] / 一条 FGFR2 定位条目），含负口袋采样
C) 断言：family_idx 注入且与 anno 一致；neg_member ∈ {F1,F4,F3}；neg_id ∈ 池键集；
   负侧字段形状/特征维度自洽（与主侧同一 featurizer）
D) F1×2 加权证据：p 向量数值 + 2000 次采样 F1 占比
"""
import csv
import json
import os
import sys

import numpy as np
import torch

VENDOR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'vendor', 'targetdiff')
os.environ['FGFR2_VENDOR_ROOT'] = VENDOR
os.environ['NEG_LMDB_PATH'] = 'data/p2_neg_staging/raw_processed_final.lmdb'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'model'))
sys.path.insert(0, VENDOR)

SPLIT = 'data/split_v4b1_g5_s20260921.pt'
RAWDIR = 'data/crossdocked_v1.1_rmsd1.0_pocket10'
ANNO = 'anno/anno_master.csv'
INDEX_MAP = 'data/lmdb_index_map.json'
NEG_LMDB = os.environ['NEG_LMDB_PATH']
NEG_LABELS = 'data/p2_neg_staging/raw/neg_labels.json'

from easydict import EasyDict
from torch_geometric.transforms import Compose
import utils.transforms as trans
from datasets import get_dataset
from fgfr2_model.triple_dataset_v4b1 import TriplePocketDataset
from fgfr2_model.contrastive_model_v4b1 import family_idx_to_name

cfg = EasyDict({'name': 'pl', 'path': RAWDIR, 'split': SPLIT,
                'transform': EasyDict({'ligand_atom_mode': 'add_aromatic', 'random_rot': False})})
transform = Compose([
    trans.FeaturizeProteinAtom(),
    trans.FeaturizeLigandAtom(cfg.transform.ligand_atom_mode),
    trans.FeaturizeLigandBond(),
])
dataset, subsets = get_dataset(config=cfg, transform=transform)
print('[smoke] vendor dataset len =', len(dataset))
print('[smoke] subsets =', {k: len(v) for k, v in subsets.items()})
assert len(subsets['train']) == 132240 and len(subsets['test']) == 33390 and len(subsets['val']) == 0

byte_keys = [int(k) for k in dataset.keys]
pos_of_slot = {s: i for i, s in enumerate(byte_keys)}
fam_by_slot = {}
with open(ANNO) as f:
    for row in csv.DictReader(f):
        fam_by_slot[int(row['idx'])] = (row.get('family_label') or '').strip()
fgfr2_slots = [s for s, fam in fam_by_slot.items() if fam.lower() == 'fgfr2']
print('[smoke] anno FGFR2 slots =', len(fgfr2_slots))

train_list = [int(x) for x in torch.load(SPLIT, map_location='cpu', weights_only=False)['train']]
train_pos_set = {p: j for j, p in enumerate(train_list)}
picks = [('train[0]', 0), ('train[-1]', len(subsets['train']) - 1)]
j_fgfr2 = None
for s in sorted(fgfr2_slots):
    p = pos_of_slot.get(s)
    if p is not None and p in train_pos_set:
        j_fgfr2 = train_pos_set[p]
        picks.append(('train[FGFR2]', j_fgfr2))
        break
assert j_fgfr2 is not None, '新 split train 侧找不到 FGFR2 条目'

wrapped = TriplePocketDataset(subsets['train'], neg_lmdb_path=NEG_LMDB,
                              neg_labels_path=NEG_LABELS,
                              neg_weight={'F1': 2.0}, anno_csv=ANNO, seed=2021)
print('[smoke] TriplePocketDataset ctor ok |', wrapped._anno.summary_line())

# ---- B) 3 条完整 __getitem__（负口袋路径，触发 lazy init 载入 857 条负池） ----
items = []
for tag, j in picks:
    d = wrapped[j]
    items.append((tag, j, d))
    print(f"[smoke] full getitem {tag}: j={j} fn={d.protein_filename} "
          f"family_idx={d.family_idx}({family_idx_to_name(d.family_idx)}) "
          f"neg_member={d.neg_member} neg_id={d.neg_id} "
          f"neg_atoms={d.neg_protein_element.shape[0]} "
          f"neg_feat_dim={d.neg_protein_atom_feature.shape[1]}")

# ---- C) 断言 ----
import lmdb
db = lmdb.open(NEG_LMDB, readonly=True, lock=False, subdir=False)
with db.begin() as txn:
    pool_keys = set(int(k) for k in txn.cursor().iternext(values=False))
db.close()
prot_feat_dim = None
for tag, j, d in items:
    # family_idx 注入：与 anno（slot→family_label）一致
    pos = train_list[j]
    slot = byte_keys[pos]
    anno_fam = fam_by_slot.get(slot, '').lower()
    exp_idx = {'fgfr1': 0, 'fgfr2': 1, 'fgfr3': 2, 'fgfr4': 3,
               'other_rtk': 4, 'non_rtk_kinase': 5, 'non_kinase': 6}.get(anno_fam, 7)
    assert isinstance(d.family_idx, int) and 0 <= d.family_idx < 8, \
        f"{tag}: family_idx 非法 {d.family_idx}"
    assert d.family_idx == exp_idx, \
        f"{tag}: family_idx={d.family_idx} != anno({anno_fam})={exp_idx}"
    # 负样本合法性
    assert d.neg_member in ('F1', 'F3', 'F4'), \
        f"{tag}: neg_member={d.neg_member} 不在锚集 {{F1,F4,F3}}"
    assert d.neg_id in pool_keys, f"{tag}: neg_id={d.neg_id} 不在负池键集"
    n = d.neg_protein_element.shape[0]
    assert d.neg_protein_pos.shape == (n, 3) and d.neg_protein_atom_to_aa_type.shape == (n,)
    assert d.neg_protein_is_backbone.shape == (n,)
    assert d.neg_protein_atom_feature.shape[1] == items[0][2].neg_protein_atom_feature.shape[1]
    assert n > 0
    if prot_feat_dim is None:
        _base = subsets['train'][j]
        prot_feat_dim = _base.protein_atom_feature.shape[1]
    assert d.neg_protein_atom_feature.shape[1] == prot_feat_dim, \
        f"{tag}: 负侧特征维 {d.neg_protein_atom_feature.shape[1]} != 主侧 {prot_feat_dim}"
print('[smoke] ASSERT-C OK: family_idx 注入一致 | neg 合法（F1/F4/F3 锚、池内、字段自洽、'
      f'特征维=主侧 {prot_feat_dim}）')
tag, _, d = items[-1]
assert d.family_idx == 1, f"FGFR2 定位条目 family_idx={d.family_idx} != 1"
print('[smoke] ASSERT-C2 OK: FGFR2 条目 family_idx=1(fgfr2)')

# ---- D) F1×2 加权证据 ----
lab_counter = {}
for lab in wrapped._labels:
    lab_counter[lab] = lab_counter.get(lab, 0) + 1
w = np.array([wrapped.neg_weight.get(lab, 1.0) for lab in wrapped._labels])
p = w / w.sum()
print(f'[smoke] pool n={len(wrapped._pool)} labels={lab_counter} '
      f'weights uniq={sorted(set(w.tolist()))} p[min,max]=[{p.min():.6f},{p.max():.6f}]')
draws = [wrapped._sample_neg_index() for _ in range(2000)]
draw_labels = [wrapped._labels[i] for i in draws]
from collections import Counter
print(f'[smoke] 2000 draws: {dict(Counter(draw_labels))} '
      f'F1 占比={sum(1 for l in draw_labels if l == "F1")/2000:.4f} '
      f'(池内 F1 占比={lab_counter.get("F1", 0)/len(wrapped._pool):.4f})')
assert set(draw_labels) <= {'F1', 'F3', 'F4'}
# 真实键口径的池成分（负池 857 键 join neg_labels.json by key）
raw_labels = json.load(open(NEG_LABELS))
key_join = Counter(raw_labels.get(str(k), '?') for k in sorted(pool_keys))
print(f'[smoke] 负池按 lmdb 键 join 标签的真实成分 = {dict(key_join)}'
      '（注：v2 旧版代码按位置装载负标签 → 实际生效全 F1；详见配置文件注释）')
print('[smoke] ALL DONE')
