# -*- coding: utf-8 -*-
"""idx 语义诊断(只读): sidecar / anno_master / descriptors 三方 idx 分布与交叉命中。"""
import pandas as pd
import numpy as np

sc = pd.read_csv('vectors/sidecar.csv',
                 usecols=['idx', 'protein_filename', 'n_atoms_raw'])
am = pd.read_csv('data/g5/anno/anno_master.csv',
                 usecols=['idx', 'protein_filename', 'n_atoms_raw'])
dq = pd.read_csv('vectors/descriptors.csv', usecols=['idx'])

for name, s in (('sidecar.idx', sc['idx']), ('anno.idx', am['idx']), ('desc.idx', dq['idx'])):
    v = s.to_numpy()
    print(name, 'n=', len(v), 'min=', int(v.min()), 'max=', int(v.max()),
          'unique=', len(np.unique(v)),
          'contiguous0N=', bool(np.array_equal(v, np.arange(len(v)))))

sc_set = set(int(x) for x in sc['idx'])
am_set = set(int(x) for x in am['idx'])
dq_set = set(int(x) for x in dq['idx'])
print('sidecar.idx set == anno.idx set:', sc_set == am_set)
print('desc.idx missing from anno.idx:', len(dq_set - am_set), 'of', len(dq_set))
print('desc.idx missing from sidecar.idx:', len(dq_set - sc_set), 'of', len(dq_set))

m = sc.merge(am, on='protein_filename', suffixes=('_sc', '_am'))
print('filename join rows:', len(m),
      '| idx equal rate:', round(float((m['idx_sc'] == m['idx_am']).mean()), 6),
      '| n_atoms equal rate:', round(float((m['n_atoms_raw_sc'] == m['n_atoms_raw_am']).mean()), 6))
