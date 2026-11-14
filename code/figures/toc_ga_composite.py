# -*- coding: utf-8 -*-
"""TOC/Graphical Abstract v22 -- 中幕+右幕按标杆重建(标杆: 参考样图)。
标杆要素: 白卡描边+投影 / 双色族致密 SE(3) 网络+3D 小球 / 卡下方四通道竖箭头
+ conditioning(e-) 带 / 光顺分叉弧线 / 电子云光晕 / 填充 KDE / 漏斗+公式一体
子卡 / 底部深色徽章 pill。左列 2x2 口袋保持原样。"""
import csv, json
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
from PIL import Image
from scipy.stats import gaussian_kde
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Circle,
                                Polygon, Ellipse)

PURPLE = "#5B2C87"; GREEN = "#00A087"; ORANGE = "#D95F02"
DEEP_GRN = "#14532D"; DEEP_ORG = "#7C2D12"
INK = "#272727"; GREY = "#8A8A8A"; SLATE = "#5C6B7A"
SUB = {"fgfr1": ("#B8A9C9", "#4A4458"), "fgfr2": ("#88B799", "#3D5A40"),
       "fgfr3": ("#95A8B8", "#6E5A40"), "fgfr4": ("#DDA38E", "#784432")}

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none",
                     "figure.dpi": 300, "savefig.dpi": 300})
W, H = 6.62, 3.62
M = 0.20
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

# ── 顶部标题带（紧凑横幅, 正常词距, 不触卡片）──
ax.text(0.20, 3.51, "FamDiff:", fontsize=12, fontweight="bold", color=PURPLE, va="center")
ax.text(0.98, 3.51, "family-conditioned generation in a highly conserved kinase family",
        fontsize=9.5, color=INK, va="center")

def card(x, y, w, h, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.08",
                                fc=fc, ec="none", zorder=2))
def card_s(x, y, w, h, fc, ec, lw=1.0):
    """带投影+描边的标杆式卡片。"""
    ax.add_patch(FancyBboxPatch((x+0.018, y-0.024), w, h,
                 boxstyle="round,pad=0.012,rounding_size=0.085",
                 fc="#4A4160", ec="none", alpha=0.10, zorder=1.8))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.085",
                                fc=fc, ec=ec, lw=lw, zorder=2))
def flow(x0, y0, x1, y1, cs="arc3,rad=0", color=INK, lw=1.6, ms=10, z=3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, connectionstyle=cs))
def crop_white(im, thr=735, pad=0.06):
    a = im[:, :, :3].sum(axis=2); ys, xs = np.where(a < thr)
    im = im[ys.min():ys.max()+1, xs.min():xs.max()+1, :3]
    h, w = im.shape[:2]
    ph, pw = int(h*pad), int(w*pad)
    out = np.ones((h+2*ph, w+2*pw, 3), dtype=im.dtype)
    out[ph:ph+h, pw:pw+w] = im
    return out
def load_mol_alpha(path):
    """黑底紫碳分子 -> 透明背景 RGBA(用最亮通道作 alpha, 保留半透明面)。"""
    im = np.asarray(Image.open(path).convert("RGBA")).astype(float)
    rgb, a = im[:, :, :3], im[:, :, 3]
    if a.min() >= 250:
        a = rgb.max(axis=2) / 255.0
    a = np.clip(a ** 0.85, 0, 1)
    ys, xs = np.where(a > 0.06)
    y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1
    return np.dstack([rgb[y0:y1, x0:x1], a[y0:y1, x0:x1]*255]).astype(np.uint8)
def ball(x, y, r, c, ec="#3A3A3A"):
    ax.add_patch(Circle((x, y), r, fc=c, ec=ec, lw=0.6, zorder=5))
    ax.add_patch(Circle((x-r*0.30, y+r*0.32), r*0.42, fc="white", ec="none",
                        alpha=0.45, zorder=6))
def glow(x, y, radii_alphas, c=PURPLE, z=2.3):
    for r, a in radii_alphas:
        ax.add_patch(Circle((x, y), r, fc=c, ec="none", alpha=a, zorder=z))
def badge(x, y, txt, fill, deep):
    ax.add_patch(FancyBboxPatch((x-0.30, y-0.095), 0.60, 0.19,
                 boxstyle="round,pad=0.008,rounding_size=0.09",
                 fc="white", ec=fill, lw=1.2, zorder=4))
    ax.text(x, y, txt, fontsize=9.5, fontweight="bold", color=deep,
            ha="center", va="center", zorder=5)
def head_icon(x, y, glyph, fill):
    ax.add_patch(Circle((x, y), 0.088, fc=fill, ec="none", zorder=5))
    ax.text(x+0.002, y-0.005, glyph, fontsize=9.5, fontweight="bold", color="white",
            ha="center", va="center", zorder=6, fontfamily="DejaVu Sans")
def pick_ticks(lo, hi):
    c = [t for t in range(-14, 0) if lo <= t <= hi]
    return [c[0], c[len(c)//2], c[-1]] if len(c) >= 3 else c

# ══════════ 左列(不动) ══════════
LX, LW = M, 1.90
card(LX, 3.02, LW, 0.40, "#F0EDE8")
ax.text(LX+0.10, 3.29, "four pockets, one family", fontsize=9.5, color=INK,
        fontweight="bold", va="center")
ax.text(LX+0.10, 3.12, "92% pocket-lining identity", fontsize=8.5, color=PURPLE,
        fontweight="bold", va="center")
cells = ["fgfr1", "fgfr2", "fgfr3", "fgfr4"]
cw, chh = 0.88, 0.94
gx0 = LX
row0_y, row1_y = 2.84-chh, 2.84-chh-0.30-chh
for i, rec in enumerate(cells):
    row, col = divmod(i, 2)
    cx = gx0 + col*(cw+0.14)
    cy = row0_y if row == 0 else row1_y
    sub = ax.inset_axes([cx/W, cy/H, cw/W, chh/H], transform=ax.transAxes)
    sub.axis("off")
    sub.imshow(crop_white(mpimg.imread(str(ASSETS / f"toc13_{rec}.png"))))
    badge(cx+cw/2, cy-0.13, rec.upper(), SUB[rec][0], SUB[rec][1])
ax.text(LX+0.02, M+0.11, "pocket residues \u22645.5 \u00c5 of the ligand",
        fontsize=6.5, color=GREY, ha="left", va="center")

flow(2.00, 2.20, 2.27, 2.20, lw=1.5, ms=10)

# ══════════ 中列: FamDiff 模型卡(标杆式白卡+描边+投影) ══════════
CX, CW_, CY, CH = 2.26, 1.26, 1.78, 1.36
card_s(CX, CY, CW_, CH, "#FFFFFF", "#C6BFD4", lw=1.1)
mcx = CX + CW_/2
ax.text(mcx, CY+CH-0.155, "FamDiff", fontsize=13.5, fontweight="bold",
        color=PURPLE, ha="center", va="center")
ax.text(mcx, CY+CH-0.305, "SE(3) diffusion", fontsize=7.3, color=GREY,
        ha="center", va="center")

# 电子云光晕 + 双色族 SE(3) 网络(紫族=生成分子, 石板灰=蛋白上下文)
ngx, ngy = mcx, 2.33
glow(ngx, ngy, [(0.62, 0.028), (0.54, 0.040), (0.46, 0.052), (0.38, 0.064),
                (0.30, 0.078)])
nodes = np.array([[0.00,-0.34],[0.21,-0.27],[0.34,-0.10],[0.32,0.10],[0.18,0.25],
                  [-0.02,0.33],[-0.22,0.24],[-0.33,0.06],[-0.30,-0.14],[-0.16,-0.28],
                  [0.10,-0.13],[0.12,0.12],[-0.10,0.10],[-0.12,-0.12],[0.00,0.00],
                  [0.26,0.02],[0.40,0.16],[-0.38,0.18],[0.36,-0.24],[-0.34,-0.26]])
node_cols = ["#8C6BB1","#95A8B8","#5B2C87","#95A8B8","#B39AC9","#95A8B8","#5B2C87",
             "#8C6BB1","#95A8B8","#5B2C87","#B39AC9","#95A8B8","#8C6BB1","#B39AC9",
             "#5B2C87","#95A8B8","#8C6BB1","#B39AC9","#95A8B8","#8C6BB1"]
nodes_s = nodes * [1.24, 1.02]
for i in range(len(nodes_s)):
    for j in range(i+1, len(nodes_s)):
        d = np.linalg.norm(nodes_s[i]-nodes_s[j])
        if d < 0.34:
            ax.plot([ngx+nodes_s[i,0], ngx+nodes_s[j,0]],
                    [ngy+nodes_s[i,1], ngy+nodes_s[j,1]],
                    color="#D9D3E4", lw=0.7, zorder=3)
        elif d < 0.47 and (i+j) % 3 == 0:
            ax.plot([ngx+nodes_s[i,0], ngx+nodes_s[j,0]],
                    [ngy+nodes_s[i,1], ngy+nodes_s[j,1]],
                    color="#D9D3E4", lw=0.5, alpha=0.45, zorder=3)
for (nx, ny), c in zip(nodes_s, node_cols):
    ball(ngx+nx, ngy+ny, 0.029, c)

# 四通道注入箭头 + 竖排标签(标杆式), 下方 conditioning(e-) 带
routes = ["add v1", "FiLM v2", "ctx v3", "label B1"]
for k, rt in enumerate(routes):
    x = CX + 0.22 + k*(CW_-0.44)/3
    flow(x, 1.32, x, 1.76, lw=1.1, ms=7.5, color=INK)
    ax.text(x-0.055, 1.49, rt, fontsize=6.0, color=GREY, ha="center",
            va="center", rotation=90)
ax.add_patch(FancyBboxPatch((CX+0.07, 1.02), CW_-0.14, 0.25,
             boxstyle="round,pad=0.010,rounding_size=0.09",
             fc="#F3EFF9", ec=PURPLE, lw=0.9, zorder=2))
ax.text(mcx, 1.145, "conditioning ($e^-$)", fontsize=8.5, color=PURPLE,
        ha="center", va="center", fontweight="bold", zorder=3)

# 分叉动线: 卡右边缘中点同源, 陡入两卡左边线(不擦边)
flow(3.57, 2.46, 3.665, 3.00, cs="arc3,rad=-0.20", color="#1E7A45", lw=1.6, ms=11)
flow(3.57, 2.46, 3.665, 1.02, cs="arc3,rad=0.04", color="#B45309", lw=1.6, ms=11)

# ══════════ 右上: 绿卡 DELIVERED ══════════
RX, RW = 3.66, 2.76
gy, gh_ = 1.86, 1.56
card_s(RX, gy, RW, gh_, "#EAF5EF", "#A8CDB8", lw=1.0)
head_icon(RX+0.17, gy+gh_-0.16, "\u2713", GREEN)
ax.text(RX+0.32, gy+gh_-0.16, "FAMILY LEVEL: DELIVERED", fontsize=10.5,
        fontweight="bold", color=DEEP_GRN, va="center")

# 生成分子: 紫碳+半透明面(透明化), 背后 6 层电子云光晕(平滑无接缝)
mx, my, mw, mh = RX+0.14, gy+0.26, 0.98, 0.96
glow(mx+mw/2, my+mh/2, [(0.66, 0.018), (0.58, 0.026), (0.50, 0.036), (0.42, 0.048),
                        (0.34, 0.062), (0.26, 0.078)])
mol = ax.inset_axes([mx/W, my/H, mw/W, mh/H], transform=ax.transAxes)
mol.axis("off")
mol.imshow(load_mol_alpha(str(ASSETS / "toc23_mol.png")), zorder=3)

# famdiff vs base 真实 KDE(稳健百分位窗口) + Δ0.8 标注
kde = json.load(open(Path(__file__).resolve().parent / "data" / "kde_data.json"))
axK = ax.inset_axes([(RX+1.20)/W, (gy+0.50)/H, 1.48/W, 0.74/H], transform=ax.transAxes)
vb = np.array(kde["base"]["vina"]); vf = np.array(kde["famdiff_label"]["vina"])
lo = min(np.percentile(vb, 0.5), np.percentile(vf, 0.5)) - 0.30
hi = max(np.percentile(vb, 99.5), np.percentile(vf, 99.5)) + 0.30
xs = np.linspace(lo, hi, 320)
kb, kf = gaussian_kde(vb), gaussian_kde(vf)
yb, yf = kb(xs), kf(xs)
ymax0 = max(yf.max(), yb.max())
axK.fill_between(xs, yb, color=SLATE, alpha=0.18, lw=0, zorder=2)
axK.fill_between(xs, yf, color=PURPLE, alpha=0.18, lw=0, zorder=2)
axK.plot(xs, yf, color=PURPLE, lw=1.9, zorder=4, label="FamDiff-label")
axK.plot(xs, yb, color=SLATE, lw=1.6, zorder=4, label="best baseline")
axK.set_xlim(lo, hi); axK.set_ylim(0, ymax0*1.88)
xb, xf = vb.mean(), vf.mean()
axK.vlines([xb, xf], 0, ymax0*1.24, colors=["#9AA5AE", "#8C6BB1"],
           lw=0.7, alpha=0.55, linestyle=(0, (3, 2)), zorder=3)
pad_x = (xb-xf)*0.10
ya = ymax0*1.38
axK.plot([xf+pad_x, xb-pad_x], [ya, ya], color=DEEP_GRN, lw=1.3,
         solid_capstyle="butt", zorder=5)
for xe in (xf+pad_x, xb-pad_x):
    axK.plot([xe, xe], [ya-ymax0*0.05, ya], color=DEEP_GRN, lw=1.1, zorder=5)
axK.text((xb+xf)/2, ymax0*1.63, "+0.8 kcal/mol", fontsize=8.5, fontweight="bold",
         color=DEEP_GRN, ha="center", va="center")
axK.set_yticks([]); axK.set_xticks(pick_ticks(lo, hi))
axK.set_facecolor("none")
axK.tick_params(labelsize=6.3, length=2, width=0.5, colors=GREY)
for s in ("top", "right", "left"): axK.spines[s].set_visible(False)
axK.spines["bottom"].set_color("#A8CDB8"); axK.spines["bottom"].set_linewidth(0.8)
leg = axK.legend(loc="lower right", fontsize=6.3, frameon=True, handlelength=1.0,
                 borderpad=0.25, labelspacing=0.25)
leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none")
leg.get_frame().set_alpha(0.9)
ax.text(RX+0.14, gy+0.13, "QED 0.554 \u00b7 NN similarity 0.19", fontsize=9.5,
        color=DEEP_GRN, va="center", fontweight="bold")

# ══════════ 右下: 橙卡 BOUNDED ══════════
oy, oh_ = 0.20, 1.54
card_s(RX, oy, RW, oh_, "#FDF1E7", "#E5BE96", lw=1.0)
head_icon(RX+0.17, oy+oh_-0.115, "\u2717", ORANGE)
ax.text(RX+0.32, oy+oh_-0.115, "SUBTYPE LEVEL: BOUNDED", fontsize=10.5,
        fontweight="bold", color=DEEP_ORG, va="center")
ax.text(RX+0.14, 1.50, "selectivity panel (four subtypes)", fontsize=6.3,
        color=GREY, va="center")

# FGFR1-4 四条真实 KDE 重叠(四色=徽章色), 图例一行置于图内上部天空
vals4 = {}
for r in (1, 2, 3, 4):
    b_expt = (Path(__file__).resolve().parents[2] /
              "data/b_expt/normal_FGFR{}.csv")
    with open(b_expt.format(r)) as f:
        vv = []
        for row in csv.DictReader(f):
            try: vv.append(float(row["minimize"]))
            except (ValueError, TypeError): pass
    vals4[r] = np.array(vv)
lo2 = min(np.percentile(v, 0.5) for v in vals4.values()) - 0.30
hi2 = max(np.percentile(v, 99.5) for v in vals4.values()) + 0.30
xs2 = np.linspace(lo2, hi2, 320)
axK2 = ax.inset_axes([(RX+0.12)/W, 0.90/H, 1.78/W, 0.54/H], transform=ax.transAxes)
ymax2 = 0.0
for r in (4, 1, 3, 2):
    yy = gaussian_kde(vals4[r])(xs2)
    ymax2 = max(ymax2, yy.max())
    axK2.plot(xs2, yy, color=SUB[f"fgfr{r}"][0], lw=2.0, zorder=3)
axK2.set_xlim(lo2, hi2); axK2.set_ylim(0, ymax2*1.55)
axK2.set_yticks([]); axK2.set_xticks(pick_ticks(lo2, hi2))
axK2.set_facecolor("none")
axK2.tick_params(labelsize=6.3, length=2, width=0.5, colors=GREY)
for s in ("top", "right", "left"): axK2.spines[s].set_visible(False)
axK2.spines["bottom"].set_color("#E5BE96"); axK2.spines["bottom"].set_linewidth(0.8)
for k, r in enumerate((1, 2, 3, 4)):
    lx = RX + 0.16 + k*0.44
    ax.plot([lx, lx+0.085], [1.365]*2, color=SUB[f"fgfr{r}"][0], lw=1.8, zorder=3)
    ax.text(lx+0.105, 1.365, f"FGFR{r}", fontsize=6.2, color=INK,
            va="center", zorder=3)

# 置换语义: 单行 e- normal <-> permuted + 交换环(刻度下干净带)
ax.text(RX+0.14, 0.59, "$e^-$ normal", fontsize=7.2, color=INK, va="center")
ax.text(RX+1.20, 0.59, "$e^-$ permuted", fontsize=7.2, color=INK, va="center")
sx, sy = RX+0.90, 0.59
ax.add_patch(FancyArrowPatch((sx-0.062, sy+0.030), (sx+0.062, sy+0.030),
             arrowstyle="-|>", mutation_scale=6.5, color="#B45309", lw=1.1,
             zorder=3, connectionstyle="arc3,rad=0.45"))
ax.add_patch(FancyArrowPatch((sx+0.062, sy-0.030), (sx-0.062, sy-0.030),
             arrowstyle="-|>", mutation_scale=6.5, color="#B45309", lw=1.1,
             zorder=3, connectionstyle="arc3,rad=0.45"))
ball(sx-0.046, sy, 0.013, PURPLE)
ball(sx+0.046, sy, 0.013, PURPLE)

# 信息预算: 漏斗+公式一体子卡(无边框白底, 宽松内边距)
fx = RX+2.34
ax.add_patch(FancyBboxPatch((fx-0.39, 0.92), 0.78, 0.58,
             boxstyle="round,pad=0.010,rounding_size=0.07",
             fc="white", ec="none", zorder=2.2))
ax.text(fx, 1.425, "information budget", fontsize=6.2, color=GREY,
        ha="center", va="center", zorder=3)
tiers = [((0.34, 0.28), "#F5DFC4"), ((0.26, 0.21), "#EFCFA8"), ((0.19, 0.13), "#E8BD8C")]
ty = 1.36
for (wt, wb), fc_ in tiers:
    ax.add_patch(Polygon([(fx-wt/2, ty), (fx+wt/2, ty), (fx+wb/2, ty-0.055),
                          (fx-wb/2, ty-0.055)], closed=True, fc=fc_,
                         ec="#8A5A2B", lw=0.7, zorder=3))
    ty -= 0.067
ax.text(fx, 1.045, "$B(Y_k){=}I(Z^-;Y_k)$", fontsize=6.5, color=INK,
        ha="center", va="center", zorder=3)

# 底部行: 深色徽章 pill + 因果结论两行(置换不动面板)
ax.add_patch(FancyBboxPatch((RX+0.14, 0.27), 0.74, 0.18,
             boxstyle="round,pad=0.010,rounding_size=0.09",
             fc=DEEP_ORG, ec="none", zorder=3))
ax.text(RX+0.51, 0.36, "FGFR4  $n$ = 7", fontsize=7.5, color="white",
        fontweight="bold", ha="center", va="center", zorder=4)
ax.text(RX+1.00, 0.425, "family label permuted $\\rightarrow$", fontsize=7.5,
        color=DEEP_ORG, ha="left", va="center", fontweight="bold")
ax.text(RX+1.00, 0.295, "panel unmoved \u00b7 $p$ = 0.44\u20130.96", fontsize=7.5,
        color=DEEP_ORG, ha="left", va="center", fontweight="bold")

OUT = str(Path(__file__).resolve().parent /
          "outputs/figs/toc_ga_composite")
from pathlib import Path as _P; _P(OUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT + ".png"); fig.savefig(OUT + ".svg"); fig.savefig(OUT + ".pdf")
print("saved v25", OUT)

# ── 程序化自查: 四缘零截断 + 文字重叠 ──
img = np.asarray(Image.open(OUT + ".png").convert("L"))
e = 3
print("edge min (255=clean): top", img[:e].min(), "bottom", img[-e:].min(),
      "left", img[:, :e].min(), "right", img[:, -e:].min())
fig.canvas.draw()
rend = fig.canvas.get_renderer()
texts = [t for t in fig.findobj(matplotlib.text.Text)
         if t.get_text() and t.get_text().strip() and t.get_visible()]
boxes = [(t, t.get_window_extent(rend)) for t in texts]
n_ov = 0
for i in range(len(boxes)):
    for j in range(i+1, len(boxes)):
        b1, b2 = boxes[i][1], boxes[j][1]
        if b1.overlaps(b2):
            n_ov += 1
            print("OVERLAP:", repr(boxes[i][0].get_text()[:26]),
                  "x", repr(boxes[j][0].get_text()[:26]))
print("text overlaps:", n_ov)
