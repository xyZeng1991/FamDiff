# -*- coding: utf-8 -*-
"""TOC/Abstract graphic for the manuscript, v3 — dual-layer narrative.

上层：FGFR1–4 口袋 → 生成分子 ✓  family level: reached
      0.8 kcal mol⁻¹ better than the best baseline；QED 0.554；novel scaffold
下层：encoder → information budget（横向漏斗）→ 4 条路线全部被终止
      4 routes, all null (p = 0.44–0.96)

ACS 3.25×1.75 in / 300 dpi。
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7,
    "figure.dpi": 300, "savefig.dpi": 300,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})

PURPLE = "#5B2C87"
GREEN = "#00A087"
BLUE = "#3C5488"
INK = "#2B2B2B"
ROUTE = "#B34A00"          # 四路线统一色（全 null，颜色不承载身份）
GREY = "#6E6E6E"

fig = plt.figure(figsize=(3.25, 1.75))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 10.0)
ax.set_ylim(0, 5.4)
ax.axis("off")

# ───────────── 上层：家族级 = 已达成 ─────────────
y1 = 4.05
# 口袋：四个亚型叠合示意（4 个小簇，代表 FGFR1–4 同一口袋）
centres = [(0.95, y1 + 0.28), (1.55, y1 + 0.34), (1.95, y1 - 0.10), (1.35, y1 - 0.30)]
for (cx, cy) in centres:
    for k in range(5):
        a = 2 * np.pi * k / 5 + 0.4
        ax.add_patch(Circle((cx + 0.16 * np.cos(a), cy + 0.14 * np.sin(a)), 0.085,
                            fc="0.88", ec="0.40", lw=0.5, zorder=2))
ax.text(1.45, y1 - 0.92, "FGFR1–4 pocket", ha="center", fontsize=6.6,
        color="0.25")

# 箭头
ax.add_patch(FancyArrowPatch((2.30, y1), (2.72, y1), arrowstyle="-|>",
                             mutation_scale=8, color="0.40", lw=1.0))

# 生成分子：完整苯环 + 两条取代基（无断键）
cx, cy, r = 3.35, y1, 0.30
ang = np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 6
ring = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in ang]
for i in range(6):
    ax.plot([ring[i][0], ring[(i + 1) % 6][0]],
            [ring[i][1], ring[(i + 1) % 6][1]], color=PURPLE, lw=1.5, zorder=3)
# 对位两条取代基（完整连线，不悬空）
ax.plot([ring[0][0], ring[0][0] - 0.30], [ring[0][1], ring[0][1] + 0.17],
        color=PURPLE, lw=1.5, zorder=3)
ax.plot([ring[3][0], ring[3][0] + 0.30], [ring[3][1], ring[3][1] - 0.17],
        color=PURPLE, lw=1.5, zorder=3)

# 成功标记
ax.add_patch(Circle((4.10, y1 + 0.40), 0.20, fc=GREEN, ec="white", lw=0.9,
                    zorder=4))
ax.text(4.10, y1 + 0.40, "\u2713", ha="center", va="center", fontsize=7.5,
        color="white", fontweight="bold", zorder=5)

ax.text(4.40, y1 + 0.42, "family level: reached", fontsize=7.4, color=GREEN,
        fontweight="bold", va="center")
ax.text(4.40, y1 + 0.02, "0.8 kcal mol$^{-1}$ vs. best baseline",
        fontsize=6.7, color=INK, va="center")
ax.text(4.40, y1 - 0.38, "QED 0.554; novel scaffold", fontsize=6.7,
        color=INK, va="center")

# ───────────── 分隔 ─────────────
ax.plot([0.55, 9.45], [2.96, 2.96], color="#BFBFBF", lw=0.8, ls=(0, (2.5, 2)))

# ───────────── 下层：亚型级 = 全 null ─────────────
y2 = 1.62
# encoder
ax.add_patch(FancyBboxPatch((0.45, y2 - 0.40), 1.25, 0.80,
                            boxstyle="round,pad=0.02,rounding_size=0.05",
                            fc="white", ec="0.35", lw=0.9, zorder=3))
ax.text(1.075, y2, "encoder", ha="center", va="center", fontsize=6.6,
        color="0.18", zorder=4)
ax.add_patch(FancyArrowPatch((1.78, y2), (1.98, y2), arrowstyle="-|>",
                             mutation_scale=8, color="0.40", lw=1.0))

# 横向漏斗：宽端在左（高 0.72）→ 窄端在右（高 0.26）
fx0, fx1 = 2.02, 2.72
for i, a in enumerate((0.55, 0.36, 0.22)):
    x_a = fx0 + (fx1 - fx0) * i / 3
    x_b = fx0 + (fx1 - fx0) * (i + 1) / 3
    h_a = 0.72 - 0.46 * i / 3
    h_b = 0.72 - 0.46 * (i + 1) / 3
    ax.add_patch(mpatches.Polygon(
        [(x_a, y2 - h_a / 2), (x_b, y2 - h_b / 2),
         (x_b, y2 + h_b / 2), (x_a, y2 + h_a / 2)],
        closed=True, fc=BLUE, ec=BLUE, lw=0.4, alpha=a, zorder=2))
ax.text(2.37, y2 - 0.62, "information budget", ha="center", va="top",
        fontsize=6.6, color=BLUE)

# 汇聚点 → 四条路线 → 墙
wall_x = 6.15
ax.plot([wall_x, wall_x], [y2 - 0.92, y2 + 1.00], color="0.25", lw=3.0,
        solid_capstyle="butt", zorder=3)
y_ends = [y2 + 0.76, y2 + 0.26, y2 - 0.24, y2 - 0.74]
for ye in y_ends:
    ax.add_patch(FancyArrowPatch((2.86, y2), (wall_x - 0.04, ye),
                                 arrowstyle="-|>", mutation_scale=8,
                                 color=ROUTE, lw=1.1,
                                 connectionstyle="arc3,rad=0.05", zorder=2))
    ax.plot([wall_x + 0.02], [ye], marker="x", ms=6.0, mew=1.6, color=ROUTE,
            zorder=4)

# p 值（墙右）
for ye, p in zip(y_ends, ["0.55", "0.64", "0.96", "0.44"]):
    ax.text(wall_x + 0.20, ye, p, fontsize=6.7, color="0.28", va="center",
            zorder=4)

# 墙标签 + 结论（放大到与上层同级）
ax.text(0.55, y2 + 0.92, "subtype level: 4/4 null", fontsize=7.4,
        color=ROUTE, fontweight="bold", va="center", ha="left")
ax.text(3.55, 0.42, "4 routes, all null", fontsize=6.7,
        color=ROUTE, fontweight="bold", va="center")
ax.text(3.55, 0.14, "$p$ = 0.44\u20130.96", fontsize=6.5,
        color="0.30", va="center")

outdir = Path("outputs/figs")
outdir.mkdir(parents=True, exist_ok=True)
fig.savefig(outdir / "toc_graphic_p1.pdf", bbox_inches=None, pad_inches=0)
fig.savefig(outdir / "toc_graphic_p1.png", bbox_inches=None, pad_inches=0,
            dpi=300)
plt.close(fig)
print("saved", outdir / "toc_graphic_p1.pdf")
