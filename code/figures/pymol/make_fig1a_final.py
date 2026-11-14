#!/usr/bin/env python3
"""Fig 1a final (Option A): PyMOL superposition + pocket strip, embedded into
the existing fig1_landscape_assemble panel-a slot (left ~40%)."""
import json, subprocess, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

D = '../assets'
PURPLE='#7B4FA8'; BLUE='#4A7EBB'; GREEN='#37A05A'; ORANGE='#C97B29'
C_CYS='#D95F02'; C_ASN='#1F9EC9'; C_ALA='#2E9E77'; GRAY='#8A8A8A'; DARK='#1A1A1A'
KEY_SITES = {491: ('C491', C_CYS), 549: ('N549\u2020', C_ASN), 567: ('A567', C_ALA)}

S = json.load(open(f'{D}/strip_data.json'))
rows, identity_pct = S['strip'], S['identity_pct']

def load_rgba(name): return Image.open(f'{D}/{name}').convert('RGBA')
def content_bbox(img, thresh=12):
    a = np.asarray(img.getchannel('A')); ys, xs = np.where(a > thresh)
    return (xs.min(), ys.min(), xs.max(), ys.max())
def cropped_arr(name, bbox, pad=26):
    im = load_rgba(name); b = list(bbox)
    b[0]=max(0,b[0]-pad); b[1]=max(0,b[1]-pad); b[2]=min(im.width-1,b[2]+pad); b[3]=min(im.height-1,b[3]+pad)
    im = im.crop(b); bg = Image.new('RGBA', im.size, (255,255,255,255))
    return np.asarray(Image.alpha_composite(bg, im).convert('RGB'))

# 单面板 Fig 1a（左右结构：叠合 + 条带），输出到 figs/fig_famdiff_fig1a.*
fig = plt.figure(figsize=(6.5, 2.9), dpi=600)
fig.patch.set_facecolor('white')

# ---- 左：叠合（约 47%）----
axi = fig.add_axes([0.012, 0.03, 0.438, 0.93])
axi.imshow(cropped_arr('optA.png', content_bbox(load_rgba('optA.png'))))
axi.set_axis_off()
chip = dict(boxstyle='round,pad=0.35', fc='white', ec='#CCCCCC', lw=0.7, alpha=0.93)
axi.text(0.30, 0.965, 'FGFR2 (purple) + FGFR1 (blue, ghost)',
         transform=axi.transAxes, ha='left', va='top', fontsize=7.2, color=DARK,
         bbox=chip, zorder=5)
for i, (lab, col) in enumerate([('C491', C_CYS), ('N549\u2020', C_ASN), ('A567', C_ALA)]):
    y = 0.115 - i * 0.062
    axi.plot([0.32], [y], marker='o', ms=4.5, color=col, transform=axi.transAxes,
             clip_on=False, zorder=6)
    axi.text(0.34, y, lab, transform=axi.transAxes, ha='left', va='center',
             fontsize=7.0, color=col, zorder=6, fontweight='bold')

# ---- 右：口袋条带（约 53%）----
axs = fig.add_axes([0.468, 0.055, 0.525, 0.845])
axs.set_xlim(-0.7, len(rows) - 0.3)
axs.set_ylim(-2.12, 3.30)
axs.set_axis_off()
for k in range(1, len(rows)):
    if rows[k]['num'] != rows[k-1]['num'] + 1:
        axs.plot([k-0.5, k-0.5], [-0.40, 1.45], color='#BBBBBB', lw=0.7,
                 ls=(0,(1.5,2)), zorder=1)
yletter = 0.42; cell_h = 1.0
var_idx = 0
for k, r in enumerate(rows):
    num = r['num']; letter = r['one']; cons = r['conserved']
    if num in KEY_SITES:
        lab, col = KEY_SITES[num]
        axs.add_patch(Rectangle((k-0.46, yletter-cell_h/2), 0.92, cell_h,
                                facecolor=col, edgecolor='none', zorder=2))
        axs.text(k, yletter, letter, ha='center', va='center', fontsize=8,
                 fontweight='bold', color='white', family='DejaVu Sans Mono', zorder=3)
        axs.plot([k,k],[yletter+cell_h/2+0.06, 2.35], color=col, lw=1.8, zorder=2)
        axs.text(k, 2.50, lab, ha='center', va='bottom', fontsize=7,
                 fontweight='bold', color=col, zorder=3)
    else:
        axs.text(k, yletter, letter, ha='center', va='center', fontsize=8,
                 fontweight='bold', color=(GRAY if cons else DARK),
                 family='DejaVu Sans Mono', zorder=3)
    numtxt = '549\u2020' if num == 549 else str(num)
    stagger = 1.00 if (k % 2 == 0) else 1.36
    axs.text(k, yletter-stagger, numtxt, ha='center', va='center', fontsize=7.0,
             color=(GRAY if cons else DARK), family='DejaVu Sans Mono', zorder=3)
    if not cons:
        subs = []
        if r['others']['FGFR3'] != r['one']: subs.append('3:'+r['others']['FGFR3'])
        if r['others']['FGFR4'] != r['one']: subs.append('4:'+r['others']['FGFR4'])
        # 相邻取代位点标签横向相撞：奇数次序向外横移 0.7 格错开（不新增行）
        sub_dx = 0.7 if (var_idx % 2 == 1) else -0.7
        axs.text(k+sub_dx, yletter-1.74, ' '.join(subs), ha='center', va='center',
                 fontsize=6.2, color=DARK, family='DejaVu Sans Mono', zorder=3)
        var_idx += 1
axs.text(-0.62, 3.25, 'FGFR2 ATP-pocket residues \u22645.5 \u00c5 of inhibitor',
         ha='left', va='top', fontsize=7, color=DARK, fontweight='bold')
axs.text(-0.62, 2.94, 'gray = identical in FGFR1/3/4 \u00b7 black = substituted',
         ha='left', va='top', fontsize=6.5, color='#555555')
axs.text(-0.62, -1.58, f'pocket-lining identity {identity_pct:.0f}% (24/26, FGFR1\u20134)',
         ha='left', va='top', fontsize=7.0, color=DARK, fontweight='bold')
axs.text(-0.62, -1.86, '\u2020 N549 = molecular-brake Asn, 8 \u00c5 from ligand',
         ha='left', va='top', fontsize=6.0, color='#777777')

OUT = '../assets/fig1a_optionA'
fig.savefig(OUT + '.pdf'); fig.savefig(OUT + '.png', dpi=300)
print('saved', OUT)
