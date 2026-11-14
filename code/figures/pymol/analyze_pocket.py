#!/usr/bin/env python3
"""Extract FGFR2 pocket residues, map to FGFR1/3/4 via NW alignment, compute identity."""
import json

THREE2ONE = {
    'GLY':'G','ALA':'A','VAL':'V','LEU':'L','ILE':'I','PRO':'P','PHE':'F','TYR':'Y',
    'TRP':'W','SER':'S','THR':'T','CYS':'C','MET':'M','ASN':'N','GLN':'Q','ASP':'D',
    'GLU':'E','LYS':'K','ARG':'R','HIS':'H'}

AA2STD = {'MSE':'M','SEP':'S','TPO':'T','CSD':'C','CAS':'C','HYP':'P','PTR':'Y','MLY':'K','KCX':'K'}

def read_pdb(path):
    """Return (seq, resmap) for first polymer chain: seq=list of (num, one_letter)."""
    lines = open(path).readlines()
    chain = None
    resmap = {}          # num -> one letter (first occurrence)
    order = []
    seen_chains = {}
    for l in lines:
        if l.startswith('ATOM'):
            ch = l[21]
            if l[17].strip() and l[17] != ' ':  # altloc indicator column 16; ignore
                pass
            alt = l[16]
            resn = l[17:20].strip()
            num = int(l[22:26])
            icode = l[26]
            key = (num, icode)
            seen_chains.setdefault(ch, 0)
            seen_chains[ch] += 1
    # pick chain with most atoms
    best = max(seen_chains, key=lambda c: seen_chains[c])
    for l in lines:
        if l.startswith('ATOM') and l[21] == best and l[16] in (' ', 'A'):
            resn = l[17:20].strip()
            num = int(l[22:26])
            icode = l[26]
            key = (num, icode)
            if key not in resmap:
                one = THREE2ONE.get(resn, AA2STD.get(resn, 'X'))
                resmap[key] = (one, resn)
                order.append(key)
    return best, order, resmap

def nw_align(a, b, match=2, mism=-1, gopen=-6, gext=-0.5):
    """Global alignment with affine gaps. Returns list of (i,j) aligned index pairs."""
    n, m = len(a), len(b)
    # simple affine: use linear-with-open approximation via 3 matrices
    NEG = -1e9
    M = [[NEG]*(m+1) for _ in range(n+1)]
    Ix = [[NEG]*(m+1) for _ in range(n+1)]  # gap in b (consume a)
    Iy = [[NEG]*(m+1) for _ in range(n+1)]  # gap in a (consume b)
    M[0][0] = 0
    for i in range(1, n+1):
        Ix[i][0] = gopen + gext*(i-1)
    for j in range(1, m+1):
        Iy[0][j] = gopen + gext*(j-1)
    for i in range(1, n+1):
        ai = a[i-1]
        for j in range(1, m+1):
            s = match if ai == b[j-1] else mism
            M[i][j] = max(M[i-1][j-1], Ix[i-1][j-1], Iy[i-1][j-1]) + s
            Ix[i][j] = max(M[i-1][j] + gopen, Ix[i-1][j] + gext, Iy[i-1][j] + gopen)
            Iy[i][j] = max(M[i][j-1] + gopen, Iy[i][j-1] + gext, Ix[i][j-1] + gopen)
    # traceback
    pairs = []
    i, j = n, m
    # find best end state
    states = []
    best_score = max(M[n][m], Ix[n][m], Iy[n][m])
    if best_score == M[n][m]: st = 'M'
    elif best_score == Ix[n][m]: st = 'Ix'
    else: st = 'Iy'
    while i > 0 or j > 0:
        if st == 'M':
            pairs.append((i-1, j-1)); 
            prev = max(M[i-1][j-1], Ix[i-1][j-1], Iy[i-1][j-1])
            st = 'M' if prev == M[i-1][j-1] else ('Ix' if prev == Ix[i-1][j-1] else 'Iy')
            i -= 1; j -= 1
        elif st == 'Ix':
            prev = max(M[i-1][j] + gopen, Ix[i-1][j] + gext, Iy[i-1][j] + gopen)
            if prev == M[i-1][j] + gopen: st = 'M'
            elif prev == Iy[i-1][j] + gopen: st = 'Iy'
            i -= 1
        else:
            prev = max(M[i][j-1] + gopen, Iy[i][j-1] + gext, Ix[i][j-1] + gopen)
            if prev == M[i][j-1] + gopen: st = 'M'
            elif prev == Ix[i][j-1] + gopen: st = 'Ix'
            j -= 1
    pairs.reverse()
    return pairs, best_score

# ---- pocket residues (two-pass, 5.5 A of ligand AA2 in 1oec) ----
lines = open('1oec.pdb').readlines()
ligs = [(float(l[30:38]), float(l[38:46]), float(l[46:54])) for l in lines
        if l.startswith(('ATOM','HETATM')) and l[17:20].strip() == 'AA2']
pocket = {}
for l in lines:
    if l.startswith('ATOM'):
        xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
        if any(sum((xyz[i]-a[i])**2 for i in range(3)) <= 30.0 for a in ligs):
            pocket[int(l[22:26])] = l[17:20].strip()
pocket_nums = sorted(pocket)
print('pocket:', [(n, pocket[n]) for n in pocket_nums])

# N549 min distance to ligand
min_d, min_atom = 1e9, None
for l in lines:
    if l.startswith('ATOM') and int(l[22:26]) == 549:
        xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
        for a in ligs:
            d2 = sum((xyz[i]-a[i])**2 for i in range(3))
            if d2 < min_d:
                min_d, min_atom = d2, l[12:16].strip()
print('N549 min dist to AA2: %.2f A (atom %s)' % (min_d**0.5, min_atom))

# ---- read four kinases ----
pdbs = {
    'FGFR2': '1oec.pdb',
    'FGFR1': '1agw.pdb',
    'FGFR3': '4k33.pdb',
    'FGFR4': '4qqj.pdb',
}
seqs = {}
for k, p in pdbs.items():
    ch, order, resmap = read_pdb(p)
    seq = [resmap[key][0] for key in order]
    seqs[k] = (order, seq)
    print(k, p.split('/')[-1], 'chain', ch, 'len', len(seq))

ref_order, ref_seq = seqs['FGFR2']
ref_index = {key: i for i, key in enumerate(ref_order)}

# map each other onto FGFR2
maps = {}  # receptor -> dict ref_idx -> other one-letter
for other in ['FGFR1', 'FGFR3', 'FGFR4']:
    o_order, o_seq = seqs[other]
    pairs, score = nw_align(ref_seq, o_seq)
    m = {}
    for i, j in pairs:
        m[i] = o_seq[j]
    maps[other] = m
    print(other, 'alignment score', score)

# ---- identity over strip residues (pocket + N549) ----
strip = list(pocket_nums)
if 549 not in strip:
    strip = sorted(strip + [549])
rows = []
ident_count = 0
for num in strip:
    key = (num, ' ')
    if key not in ref_index:
        rows.append((num, pocket.get(num, 'ASN'), None, None))
        continue
    i = ref_index[key]
    r2 = ref_seq[i]
    others = {}
    for other in ['FGFR1', 'FGFR3', 'FGFR4']:
        others[other] = maps[other].get(i, '-')
    cons = (r2 == others['FGFR1'] == others['FGFR3'] == others['FGFR4'])
    if cons:
        ident_count += 1
    rows.append((num, pocket.get(num, 'ASN'), r2, others, cons))
    print(num, r2, {o: others[o] for o in others}, 'conserved' if cons else 'VAR')

n_mapped = sum(1 for r in rows if len(r) == 5)
print('strip size (incl N549):', len(strip))
print('conserved across 4:', ident_count, '/', n_mapped, '= %.1f%%' % (100*ident_count/n_mapped))

# identity on pocket only (without N549)
ident2 = sum(1 for r in rows if len(r) == 5 and r[0] in pocket and r[4])
n2 = sum(1 for r in rows if len(r) == 5 and r[0] in pocket)
print('pocket-only conserved: %d/%d = %.1f%%' % (ident2, n2, 100*ident2/n2))

out = {
    'strip': [
        {'num': r[0], 'three': r[1], 'one': r[2] if r[2] else THREE2ONE.get(r[1], 'X'),
         'others': r[3] if len(r) > 3 else {}, 'conserved': r[4] if len(r) > 4 else None}
        for r in rows],
}
json.dump(out, open('../assets/strip_data.json', 'w'), indent=1)
print('wrote strip_data.json')
