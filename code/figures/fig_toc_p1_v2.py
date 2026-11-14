# -*- coding: utf-8 -*-
"""TOC/Abstract graphic for the manuscript, v2 — dual-layer narrative.

上层（家族级）：口袋 → 分子，成功标记，ΔVina +0.8 kcal/mol / QED 0.554
下层（亚型级）：表征 → 信息预算漏斗 → 被终止，四路线全 null（p 0.44–0.96）

ACS 规格：3.25×1.75 in、300 dpi、无衬线 ≥6 pt。
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "figure.dpi": 300, "savefig.dpi": 300,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})

PURPLE = "#5B2C87"
ORANGE = "#D95F02"
GREEN = "#00A087"
BLUE = "#3C5488"
INK = "#303030"
GREY = "#8A8A8A"

fig = plt.figure(figsize=(3.25, 1.75))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 10.0)
ax.set_ylim(0, 5.4)
ax.axis("off")

# ─────────── 上层：家族级 = 已达成 ---------------------------------------
y1 = 4.15
# 口袋（灰点簇）
pocket = [(0.85, y1), (1.25, y1 + 0.45), (1.85, y1 + 0.55),
          (2.30, y1 + 0.15), (2.25, y1 - 0.45), (1.70, y1 - 0.60),
          (1.15, y1 - 0.40)]
for (px, py) in pocket:
    ax.add_patch(Circle((px, py), 0.20, fc="0.88", ec="0.35", lw=0.6, zorder=2))
for (x1_, y1_), (x2_, y2_) in zip(pocket[:-1], pocket[1:]):
    ax.plot([x1_, x2_], [y1_, y2_], color="0.45", lw=0.6, zorder=1)
ax.text(1.52, y1 - 1.05, "FGFR family pocket", ha="center", fontsize=6,
        color="0.25")

# 箭头
ax.add_patch(FancyArrowPatch((2.62, y1), (3.05, y1), arrowstyle="-|>",
                             mutation_scale=7, color="0.40", lw=0.9))

# 生成分子（简化骨架：苯环 + 取代基）
cx, cy, r = 3.85, y1, 0.30
import numpy as np
ang = np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 6
ring = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in ang]
for i in range(6):
    ax.plot([ring[i][0], ring[(i + 1) % 6][0]], [ring[i][1], ring[(i + 1) % 6][1]],
            color=PURPLE, lw=1.3, zorder=3)
ax.plot([ring[0][0], ring[0][0] - 0.34], [ring[0][1], ring[0][1] + 0.20],
        color=PURPLE, lw=1.3, zorder=3)
ax.plot([ring[3][0], ring[3][0] + 0.34], [ring[3][1], ring[3][1] - 0.18],
        color=PURPLE, lw=1.3, zorder=3)
# 成功标记
ax.add_patch(Circle((4.72, y1 + 0.42), 0.19, fc=GREEN, ec="white", lw=0.8,
                    zorder=4))
ax.text(4.72, y1 + 0.42, "\u2713", ha="center", va="center", fontsize=6.5,
        color="white", fontweight="bold", zorder=5)

# 上层文字
ax.text(5.02, y1 + 0.30, "family level: won", fontsize=7, color=GREEN,
        fontweight="bold", va="center")
ax.text(5.02, y1 - 0.12, "\u0394Vina +0.8 kcal mol$^{-1}$", fontsize=6.3,
        color=INK, va="center")
ax.text(5.02, y1 - 0.52, "QED 0.554, chemistry novel", fontsize=6.3,
        color=INK, va="center")

# ─────────── 分隔线 ------------------------------------------------------
ax.plot([0.35, 9.65], [2.82, 2.82], color="0.80", lw=0.7, ls=(0, (2, 2)))

# ─────────── 下层：亚型级 = 被预算界定 -----------------------------------
y2 = 1.62
# 表征盒
ax.add_patch(FancyBboxPatch((0.55, y2 - 0.42), 1.10, 0.84,
                            boxstyle="round,pad=0.02,rounding_size=0.05",
                            fc="white", ec="0.35", lw=0.8, zorder=3))
ax.text(1.10, y2, "encoder", ha="center", va="center", fontsize=6,
        color="0.20", zorder=4)

# 预算漏斗（三段收窄）
funnel = [
    [(2.00, y2 + 0.48), (2.62, y2 + 0.48), (2.56, y2 + 0.16), (2.06, y2 + 0.16)],
    [(2.06, y2 + 0.16), (2.56, y2 + 0.16), (2.51, y2 - 0.14), (2.11, y2 - 0.14)],
    [(2.11, y2 - 0.14), (2.51, y2 - 0.14), (2.47, y2 - 0.40), (2.15, y2 - 0.40)],
]
for pts, a in zip(funnel, (0.55, 0.38, 0.24)):
    ax.add_patch(mpatches.Polygon(pts, closed=True, fc=BLUE, ec=BLUE,
                                  lw=0.4, alpha=a, zorder=2))
ax.text(2.31, y2 - 0.72, "information\nbudget", ha="center", va="top",
        fontsize=6, color=BLUE, linespacing=1.05)

ax.add_patch(FancyArrowPatch((1.70, y2), (1.96, y2), arrowstyle="-|>",
                             mutation_scale=7, color="0.40", lw=0.9))

# 墙
wall_x = 6.55
ax.plot([wall_x, wall_x], [y2 - 0.80, y2 + 0.98], color="0.25", lw=2.2,
        solid_capstyle="butt", zorder=3)

# 四条路线被终止
route_cols = ["#E3822C", "#C03D3E", "#845B53", ORANGE]
y_ends = [y2 + 0.80, y2 + 0.36, y2 - 0.10, y2 - 0.56]
for ye, c in zip(y_ends, route_cols):
    ax.add_patch(FancyArrowPatch((2.62, y2 - 0.05), (wall_x - 0.14, ye),
                                 arrowstyle="-|>", mutation_scale=8, color=c,
                                 lw=1.0, connectionstyle="arc3,rad=0.06",
                                 zorder=2))
    ax.plot([wall_x - 0.03], [ye], marker="x", ms=4.6, mew=1.2, color=c,
            zorder=4)

# p 值（墙右侧）
for i, p in enumerate(["0.55", "0.64", "0.96", "0.44"]):
    ax.text(wall_x + 0.14, y_ends[i], p, fontsize=6, color="0.30",
            va="center", zorder=4)

# 下层文字
ax.text(0.55, y2 + 1.00, "subtype level: bounded", fontsize=7,
        color="#B34A00", fontweight="bold", va="center", ha="left")
ax.text(wall_x + 0.14, y2 - 1.02, "4 routes, all null", fontsize=6.3,
        color=INK, va="center")
ax.text(wall_x + 0.14, y2 - 1.30, "$p$ = 0.44\u20130.96", fontsize=6,
        color="0.30", va="center")

outdir = Path("outputs/figs")
outdir.mkdir(parents=True, exist_ok=True)
fig.savefig(outdir / "toc_graphic_p1.pdf", bbox_inches=None, pad_inches=0)
fig.savefig(outdir / "toc_graphic_p1.png", bbox_inches=None, pad_inches=0,
            dpi=300)
plt.close(fig)
print("saved", outdir / "toc_graphic_p1.pdf")
