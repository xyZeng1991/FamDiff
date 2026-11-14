#!/usr/bin/env python3
"""Assemble Figure 1a candidate options A/B/C from rendered PyMOL PNGs.

Outputs:
  ../assets/optionA_full.png  (superposition + pocket strip, 2:1)
  ../assets/optionB_full.png  (four-body zoom-out + legend)
  ../assets/optionC_full.png  (2x2 same-camera panels)
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import numpy as np
from PIL import Image

D = '../assets'

PURPLE = '#7B4FA8'
BLUE   = '#4A7EBB'
GREEN  = '#37A05A'
ORANGE = '#C97B29'
C_CYS  = '#D95F02'
C_ASN  = '#1F9EC9'
C_ALA  = '#2E9E77'
GRAY   = '#8A8A8A'
DARK   = '#1A1A1A'

KEY_SITES = {491: ('C491', C_CYS), 549: ('N549', C_ASN), 567: ('A567', C_ALA)}

def load_rgba(name):
    return Image.open(f'{D}/{name}').convert('RGBA')

def content_bbox(img, thresh=12):
    a = np.asarray(img.getchannel('A'))
    ys, xs = np.where(a > thresh)
    return (xs.min(), ys.min(), xs.max(), ys.max())

def cropped_arr(name, bbox, pad=6):
    im = load_rgba(name)
    b = list(bbox)
    b[0] = max(0, b[0]-pad); b[1] = max(0, b[1]-pad)
    b[2] = min(im.width-1, b[2]+pad); b[3] = min(im.height-1, b[3]+pad)
    im = im.crop(b)
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, im).convert('RGB'))

def check_texts(fig, name):
    """Warn about any text artist that extends beyond the figure canvas."""
    fig.canvas.draw()
    W, H = fig.canvas.get_width_height()
    bad = []
    for ax in fig.axes:
        arts = list(ax.texts)
        if ax.axison:
            arts += list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        for t in arts:
            if not t.get_visible():
                continue
            try:
                bb = t.get_window_extent(fig.canvas.get_renderer())
            except Exception:
                continue
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
                bad.append((t.get_text()[:45], round(bb.x0), round(bb.y0),
                            round(bb.x1), round(bb.y1)))
    for t in fig.texts:
        bb = t.get_window_extent(fig.canvas.get_renderer())
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            bad.append((t.get_text()[:45], round(bb.x0), round(bb.y0),
                        round(bb.x1), round(bb.y1)))
    if bad:
        print(f'  !! {name}: {len(bad)} text(s) overflow figure '
              f'({W}x{H}):')
        for b in bad:
            print('     ', b)
    else:
        print(f'  ok {name}: all text inside canvas')
    return bad

strip = json.load(open(f'{D}/strip_data.json'))
rows = strip['strip']
identity_pct = strip['identity_pct']

# =============================================================================
# OPTION A
# =============================================================================
def make_optionA():
    fig = plt.figure(figsize=(13.33, 6.67), dpi=300)
    fig.patch.set_facecolor('white')

    # ---- left: structure ----
    axi = fig.add_axes([0.008, 0.025, 0.487, 0.945])
    im = load_rgba('optA.png')
    axi.imshow(cropped_arr('optA.png', content_bbox(im)))
    axi.set_axis_off()
    chip = dict(boxstyle='round,pad=0.45', fc='white', ec='#CCCCCC', lw=0.8, alpha=0.93)
    axi.text(0.018, 0.952, 'FGFR2 (1oec)  +  FGFR1 (1agw, ghost)',
             transform=axi.transAxes, ha='left', va='top',
             fontsize=13, color=DARK, bbox=chip, zorder=5)
    axi.add_patch(Rectangle((0.026, 0.856), 0.30, 0.082, transform=axi.transAxes,
                            facecolor='white', edgecolor='#CCCCCC', lw=0.8,
                            alpha=0.95, zorder=4))
    for i, (lab, col) in enumerate([('C491', C_CYS), ('N549', C_ASN), ('A567', C_ALA)]):
        x = 0.040 + i * 0.100
        axi.plot([x], [0.897], marker='o', ms=9, color=col, transform=axi.transAxes,
                 clip_on=False, zorder=6)
        axi.text(x + 0.012, 0.897, lab, transform=axi.transAxes, ha='left', va='center',
                 fontsize=11.5, color=col, zorder=6, fontweight='bold')

    # ---- right: pocket strip ----
    axs = fig.add_axes([0.512, 0.055, 0.479, 0.775])
    axs.set_xlim(-0.7, len(rows) - 0.3)
    axs.set_ylim(-1.80, 3.30)
    axs.set_axis_off()

    for k in range(1, len(rows)):
        if rows[k]['num'] != rows[k-1]['num'] + 1:
            axs.plot([k - 0.5, k - 0.5], [-1.15, 1.45], color='#BBBBBB', lw=0.9,
                     ls=(0, (1.5, 2)), zorder=1)

    yletter = 0.42
    cell_h = 1.0
    for k, r in enumerate(rows):
        num = r['num']
        letter = r['one']
        cons = r['conserved']
        if num in KEY_SITES:
            lab, col = KEY_SITES[num]
            axs.add_patch(Rectangle((k - 0.46, yletter - cell_h/2), 0.92, cell_h,
                                    facecolor=col, edgecolor='none', zorder=2))
            axs.text(k, yletter, letter, ha='center', va='center', fontsize=15,
                     fontweight='bold', color='white', family='DejaVu Sans Mono', zorder=3)
            axs.plot([k, k], [yletter + cell_h/2 + 0.06, 2.35], color=col, lw=2.6, zorder=2)
            axs.text(k, 2.50, lab, ha='center', va='bottom', fontsize=12.5,
                     fontweight='bold', color=col, zorder=3)
        else:
            axs.text(k, yletter, letter, ha='center', va='center', fontsize=15,
                     fontweight='bold', color=(GRAY if cons else DARK),
                     family='DejaVu Sans Mono', zorder=3)
        numtxt = '549\u2020' if num == 549 else str(num)
        axs.text(k, yletter - 0.95, numtxt, ha='center', va='center', fontsize=7.0,
                 color=(GRAY if cons else DARK), family='DejaVu Sans Mono', zorder=3)
        if not cons:
            subs = []
            if r['others']['FGFR3'] != r['one']:
                subs.append('3:' + r['others']['FGFR3'])
            if r['others']['FGFR4'] != r['one']:
                subs.append('4:' + r['others']['FGFR4'])
            axs.text(k, yletter - 1.40, ' '.join(subs), ha='center', va='center',
                     fontsize=6.6, color=DARK, family='DejaVu Sans Mono', zorder=3)

    axs.text(-0.62, 3.22, 'FGFR2 ATP-pocket residues \u2014 \u22645.5 \u00c5 of inhibitor (1oec)',
             ha='left', va='top', fontsize=12, color=DARK, fontweight='bold')
    axs.text(-0.62, 2.92, 'gray = identical in FGFR1/3/4 \u00b7 black = substituted \u00b7 tag 4:C = Cys in FGFR4',
             ha='left', va='top', fontsize=10, color='#555555')
    axs.text(-0.62, -1.28,
             f'pocket-lining identity {identity_pct:.0f}%  (24/26, FGFR1\u20134 \u00b7 96% FGFR1\u20133)',
             ha='left', va='top', fontsize=11.5, color=DARK, fontweight='bold')
    axs.text(-0.62, -1.58,
             '\u2020 N549 = molecular-brake Asn, 8 \u00c5 from ligand \u00b7 vs WT FGFR1/3/4 (UniProt)',
             ha='left', va='top', fontsize=8.5, color='#777777')
    return fig

fig = make_optionA()
check_texts(fig, 'optionA')
fig.savefig(f'{D}/optionA_full.png', dpi=300, facecolor='white')
plt.close(fig)
print('optionA_full.png written')

# =============================================================================
# OPTION B
# =============================================================================
def emptiest_region(arr, frac_box, candidates):
    """Pick candidate anchor whose region (in pixel box) has lowest ink density."""
    H, W = arr.shape[:2]
    x0, y0, fw, fh = frac_box
    px0, py0 = int(x0 * W), int(y0 * H)
    pw, ph = int(fw * W), int(fh * H)
    ink = (arr[..., :3].min(axis=2) < 245)
    best, bestd = None, 1e9
    for c in candidates:   # each = (x, y, w, h) fraction of box
        rx0 = px0 + int(c[0] * pw); ry0 = py0 + int(c[1] * ph)
        rw = int(c[2] * pw); rh = int(c[3] * ph)
        d = ink[ry0:ry0+rh, rx0:rx0+rw].mean()
        print('    region', c, 'ink density %.3f' % d)
        if d < bestd:
            best, bestd = c, d
    return best

def make_optionB():
    fig = plt.figure(figsize=(10.0, 7.1), dpi=300)
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0.008, 0.045, 0.984, 0.932])
    im = load_rgba('optB.png')
    arr = cropped_arr('optB.png', content_bbox(im))
    ax.imshow(arr)
    ax.set_axis_off()

    # legend: 5-row chip (0.30 x 0.32 of axes) placed at emptiest corner
    candidates = [(0.015, 0.010, 0.30, 0.32), (0.688, 0.010, 0.30, 0.32),
                  (0.015, 0.665, 0.30, 0.32), (0.688, 0.665, 0.30, 0.32)]
    bx, by, _, _ = emptiest_region(arr, (0, 0, 1, 1), candidates)
    # legend box background chip (fully opaque)
    chip = Rectangle((bx, by), 0.30, 0.32, transform=ax.transAxes,
                     facecolor='white', edgecolor='#BBBBBB', lw=1.0, alpha=1.0, zorder=4)
    ax.add_patch(chip)
    lh = 0.058
    ytop = by + 0.275
    items = [(PURPLE, 1.00, 'FGFR2 (1oec)', None),
             (BLUE,   0.45, 'FGFR1 (1agw)', 'ghost'),
             (GREEN,  0.45, 'FGFR3 (4k33)', 'ghost'),
             (ORANGE, 0.45, 'FGFR4 (4qqj)', 'ghost')]
    for i, (col, alpha, lab, tag) in enumerate(items):
        y = ytop - i * lh
        ax.add_patch(Rectangle((bx + 0.015, y - 0.020), 0.026, 0.040,
                               transform=ax.transAxes, facecolor=col, alpha=alpha,
                               edgecolor=col, lw=1.0, zorder=5))
        ax.text(bx + 0.050, y, lab, transform=ax.transAxes, ha='left', va='center',
                fontsize=13, color=DARK, zorder=5)
        if tag:
            ax.text(bx + 0.215, y, tag, transform=ax.transAxes, ha='left', va='center',
                    fontsize=11, color='#777777', style='italic', zorder=5)
    ax.text(bx + 0.050, by + 0.030, 'ghost = 45% transparent', transform=ax.transAxes,
            ha='left', va='center', fontsize=10, color='#777777', zorder=5)
    fig.text(0.5, 0.010, 'ATP site, same view as A \u00b7 kinase domains superposed (4 receptors)',
             ha='center', va='bottom', fontsize=12, color='#555555')
    return fig

fig = make_optionB()
check_texts(fig, 'optionB')
fig.savefig(f'{D}/optionB_full.png', dpi=300, facecolor='white')
plt.close(fig)
print('optionB_full.png written')

# =============================================================================
# OPTION C
# =============================================================================
def make_optionC():
    names = ['optC_fgfr2.png', 'optC_fgfr1.png', 'optC_fgfr3.png', 'optC_fgfr4.png']
    u = [list(content_bbox(load_rgba(n))) for n in names]
    ub = [min(x[0] for x in u), min(x[1] for x in u),
          max(x[2] for x in u), max(x[3] for x in u)]

    fig = plt.figure(figsize=(9.0, 9.35), dpi=300)
    fig.patch.set_facecolor('white')
    panels = [
        ('optC_fgfr2.png', 'FGFR2', '1oec', PURPLE, [0.018, 0.535, 0.458, 0.400]),
        ('optC_fgfr1.png', 'FGFR1', '1agw', BLUE,   [0.524, 0.535, 0.458, 0.400]),
        ('optC_fgfr3.png', 'FGFR3', '4k33', GREEN,  [0.018, 0.075, 0.458, 0.400]),
        ('optC_fgfr4.png', 'FGFR4', '4qqj', ORANGE, [0.524, 0.075, 0.458, 0.400]),
    ]
    stroke = [pe.withStroke(linewidth=4.5, foreground='white')]
    for name, rname, pdbid, col, box in panels:
        ax = fig.add_axes(box)
        ax.imshow(cropped_arr(name, ub))
        ax.set_axis_off()
        ax.add_patch(Rectangle((0.040, 0.045), 0.016, 0.085, transform=ax.transAxes,
                               facecolor=col, edgecolor='none',
                               path_effects=[pe.withStroke(linewidth=3, foreground='white')],
                               zorder=5))
        ax.text(0.068, 0.125, rname, transform=ax.transAxes, ha='left', va='top',
                fontsize=16, fontweight='bold', color=DARK, path_effects=stroke, zorder=6)
        ax.text(0.068, 0.030, pdbid, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=10, color='#444444', path_effects=stroke, zorder=6)
    fig.text(0.5, 0.988, 'same camera, superposable folds', ha='center', va='top',
             fontsize=14, color=DARK, fontweight='bold')
    fig.text(0.5, 0.950, 'identical view & zoom \u00b7 pocket sticks on FGFR2',
             ha='center', va='top', fontsize=10.5, color='#555555')
    fig.text(0.5, 0.014, 'all four rendered from one superposition (color bar = receptor)',
             ha='center', va='bottom', fontsize=9.5, color='#777777')
    return fig

fig = make_optionC()
check_texts(fig, 'optionC')
fig.savefig(f'{D}/optionC_full.png', dpi=300, facecolor='white')
plt.close(fig)
print('optionC_full.png written')
