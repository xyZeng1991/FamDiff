#!/usr/bin/env python3
"""Evidence pack (2026-11-01): (1) ex=4 FGFR1-4 finals for all variants + armC;
(2) non-kinase specificity (1BTY/1EVE) means + per-molecule FGFR2 margins;
(3) vinardo second-scorer robustness (ordering only). All minimize column."""
import csv, glob, json, statistics as st

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repository root; data at ROOT/'data'
REDS = f'{ROOT}/data/redock'
NK = f'{ROOT}/data/nonkinase_ctrl/results'
ARMC = f'{ROOT}/data/gen_archive'
RECS = ['FGFR1', 'FGFR2', 'FGFR3', 'FGFR4']
out = {'arms': {}, 'armc': {}, 'nonkinase': {}, 'margins': {}, 'vinardo': {}}

def rows(path):
    d = {}
    n_err = 0
    for r in csv.DictReader(open(path)):
        if r['ligand'] in d or not r.get('minimize'):
            continue
        try:
            d[r['ligand']] = float(r['minimize'])
        except ValueError:
            n_err += 1
    if n_err:
        print(f'  [note] {path.rsplit("/", 1)[-1]}: {n_err} error rows skipped')
    return d

def stats(v):
    return {'n': len(v), 'mean': round(st.mean(v), 3),
            'median': round(st.median(v), 3)}

print('=== 1) ex=4 FGFR finals (variants, unified redock) ===')
for arm in ['fd_label', 'fd_ctx', 'fd_film', 'fd_add']:
    out['arms'][arm] = {rec: stats(list(rows(f'{REDS}/{arm}_{rec}.csv').values()))
                        for rec in RECS}
    print(arm, {r: out['arms'][arm][r]['mean'] for r in RECS})

print('=== armC base reference (panel parts, ex=4) ===')
for seed in ['2022', '2023']:
    out['armc'][seed] = {}
    for rec in RECS:
        agg = {}
        for f in glob.glob(f'{ARMC}/armC_sel_{seed}/dock/parts/r1_{rec}_*.csv'):
            agg.update(rows(f))
        out['armc'][seed][rec] = stats(list(agg.values()))
    print('armc', seed, {r: out['armc'][seed][r]['mean'] for r in RECS}, 'n=', out['armc'][seed]['FGFR2']['n'])

print('=== 2) non-kinase specificity (1BTY trypsin / 1EVE AChE) ===')
fgfr2 = {
    'fd_label': rows(f'{REDS}/fd_label_FGFR2.csv'),
}
for seed, tag in [('2022', 'armc22'), ('2023', 'armc23')]:
    agg = {}
    for f in glob.glob(f'{ARMC}/armC_sel_{seed}/dock/parts/r1_FGFR2_*.csv'):
        agg.update(rows(f))
    fgfr2[tag] = agg
for tag in ['fd_label', 'armc22', 'armc23']:
    out['nonkinase'][tag] = {}
    for nk in ['1BTY', '1EVE']:
        d = rows(f'{NK}/{tag}_{nk}.csv')
        out['nonkinase'][tag][nk] = stats(list(d.values()))
        # per-molecule margin: FGFR2 - nonkinase (negative = FGFR2 better)
        joint = [(fgfr2[tag][k] - d[k]) for k in d if k in fgfr2[tag]]
        out['margins'][f'{tag}_vs_{nk}'] = stats(joint)
        print(f"{tag} {nk}: mean={out['nonkinase'][tag][nk]['mean']} "
              f"FGFR2={st.mean(list(fgfr2[tag].values())):.3f} "
              f"margin(n={len(joint)}) mean={st.mean(joint):.3f} median={st.median(joint):.3f}")

print('=== 3) vinardo second scorer, FGFR2 (ordering robustness; limit-800 subsets) ===')
for tag in ['fd_label', 'armc22', 'refdrugs']:
    d = rows(f'{NK}/vinardo_{tag}_FGFR2.csv')
    out['vinardo'][tag] = stats(list(d.values()))
    vals = list(d.values())
    print(tag, 'n=', len(vals), 'mean=', round(st.mean(vals), 3),
          'median=', round(st.median(vals), 3),
          )

json.dump(out, open(f'{ROOT}/code/figures/data/evidence_pack_1101.json', 'w'), indent=1)
print('saved code/figures/data/evidence_pack_1101.json')
