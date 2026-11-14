#!/usr/bin/env python3
"""Pocket strip: FGFR2 (1oec) pocket residues within 5.5A of ligand AA2, mapped to
WT FGFR1/3/4 (UniProt) to get honest conservation for the strip coloring."""
import json

THREE2ONE = {'GLY':'G','ALA':'A','VAL':'V','LEU':'L','ILE':'I','PRO':'P','PHE':'F','TYR':'Y',
             'TRP':'W','SER':'S','THR':'T','CYS':'C','MET':'M','ASN':'N','GLN':'Q','ASP':'D',
             'GLU':'E','LYS':'K','ARG':'R','HIS':'H'}

def nw_align(a, b, match=2, mism=-1, gopen=-6, gext=-0.5):
    n, m = len(a), len(b)
    NEG = -1e9
    M = [[NEG]*(m+1) for _ in range(n+1)]
    Ix = [[NEG]*(m+1) for _ in range(n+1)]  # gap in b (consume a)
    Iy = [[NEG]*(m+1) for _ in range(n+1)]  # gap in a (consume b)
    M[0][0] = 0
    for i in range(1, n+1): Ix[i][0] = gopen + gext*(i-1)
    for j in range(1, m+1): Iy[0][j] = gopen + gext*(j-1)
    for i in range(1, n+1):
        ai = a[i-1]
        for j in range(1, m+1):
            s = match if ai == b[j-1] else mism
            M[i][j] = max(M[i-1][j-1], Ix[i-1][j-1], Iy[i-1][j-1]) + s
            Ix[i][j] = max(M[i-1][j] + gopen, Ix[i-1][j] + gext, Iy[i-1][j] + gopen)
            Iy[i][j] = max(M[i][j-1] + gopen, Iy[i][j-1] + gext, Ix[i][j-1] + gopen)
    pairs = []
    i, j, st = n, m, None
    best = max(M[n][m], Ix[n][m], Iy[n][m])
    st = 'M' if best == M[n][m] else ('Ix' if best == Ix[n][m] else 'Iy')
    while i > 0 or j > 0:
        if st == 'M':
            pairs.append((i-1, j-1))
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
    return dict(pairs), best

def load_fa(p):
    return ''.join(l.strip() for l in open(p) if not l.startswith('>'))

# pocket from 1oec (two-pass 5.5 A of AA2)
lines = open('1oec.pdb').readlines()
ligs = [(float(l[30:38]), float(l[38:46]), float(l[46:54])) for l in lines
        if l.startswith(('ATOM','HETATM')) and l[17:20].strip() == 'AA2']
pocket = {}
for l in lines:
    if l.startswith('ATOM'):
        xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
        if any(sum((xyz[i]-a[i])**2 for i in range(3)) <= 30.0 for a in ligs):
            pocket[int(l[22:26])] = l[17:20].strip()

strip_nums = sorted(pocket) + ([549] if 549 not in pocket else [])
strip_nums = sorted(strip_nums)

f2 = load_fa('uniprot_P21802.fa')
others = {'FGFR1': load_fa('uniprot_P11362.fa'),
          'FGFR3': load_fa('uniprot_P22607.fa'),
          'FGFR4': load_fa('uniprot_P22455.fa')}
maps = {o: nw_align(f2, s)[0] for o, s in others.items()}

rows = []
ncons = 0
for num in strip_nums:
    one = THREE2ONE[pocket[num]] if num in pocket else THREE2ONE['ASN']
    wt2 = f2[num-1]
    assert wt2 == one, (num, wt2, one)
    oth = {o: (others[o][maps[o][num-1]] if (num-1) in maps[o] else '-') for o in others}
    cons = all(oth[o] == one for o in oth)
    ncons += cons
    rows.append({'num': num, 'one': one, 'three': pocket.get(num, 'ASN'),
                 'others': oth, 'conserved': cons, 'in_pocket_set': num in pocket})
    print(num, one, oth, 'conserved' if cons else 'VAR  ')

n = len(rows)
print('identity: %d/%d = %.1f%%' % (ncons, n, 100*ncons/n))
json.dump({'strip': rows, 'identity_pct': round(100*ncons/n, 1)},
          open('../assets/strip_data.json', 'w'), indent=1)
print('wrote strip_data.json')
