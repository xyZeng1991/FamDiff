# -*- coding: utf-8 -*-
"""Fig 1 拼版 v2：二轮修复 —— a 面板换 Option A（叠合+残基条带），b/c 沿用 v1。

a  Option A 终版（fig1a_optionA.png，自带图例/标注，6.5×2.9in @600dpi）
b  四药 2D 结构 2×2 + 脚本层文字（mol_*.png 由 RDKit 渲染，弹头高亮）
c  选择性光谱条
面板字母 a/b/c 脚本层补齐（复查指出单嵌 a 图时漏字母）。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.lines import Line2D

PURPLE = "#5B2C87"
ORANGE = "#D95F02"
INK = "#303030"
REF = "#404040"

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})

FIGS = str(Path(__file__).resolve().parent / "outputs/figs")
ASSETS = Path(__file__).resolve().parent / "assets"
A = str(ASSETS / "fig1a_optionA.png")          # Option A 终版（宽高比 2.24:1）
MOLS = [(str(ASSETS / "mol_pemigatinib.png"), "Pemigatinib", "pan-FGFR (approved)"),
        (str(ASSETS / "mol_erdafitinib.png"), "Erdafitinib", "pan-FGFR (approved)"),
        (str(ASSETS / "mol_futibatinib.png"), "Futibatinib", "pan-FGFR, covalent (approved)"),
        (str(ASSETS / "mol_lirafugratinib.png"), "Lirafugratinib",
         "FGFR2-selective, covalent")]

# a 面板满宽 6.5in → 高 2.90in；b 两行分子 2.90in；c 光谱条 0.55in
fig = plt.figure(figsize=(6.50, 6.55), dpi=600)
gs = fig.add_gridspec(3, 1, height_ratios=[2.90, 2.90, 0.55],
                      left=0.015, right=0.985, top=0.988, bottom=0.010,
                      hspace=0.06)

# ---------------- a ----------------
axa = fig.add_subplot(gs[0])
axa.axis("off")
axa.imshow(mpimg.imread(A))
axa.text(0.008, 0.975, "a", transform=axa.transAxes, fontsize=10.5,
         fontweight="bold", va="top")

# ---------------- b ----------------
sub = gs[1].subgridspec(4, 2, height_ratios=[1, 0.20, 1, 0.20],
                        hspace=0.04, wspace=0.10)
for k, (fn, name, note) in enumerate(MOLS):
    row = 0 if k < 2 else 2
    col = k % 2
    ax = fig.add_subplot(sub[row, col])
    ax.axis("off")
    ax.imshow(mpimg.imread(fn))
    axt = fig.add_subplot(sub[row + 1, col])
    axt.axis("off")
    axt.text(0.5, 0.92, name, transform=axt.transAxes, ha="center",
             va="top", fontsize=8.0, fontweight="bold", color=INK)
    axt.text(0.5, 0.42, note, transform=axt.transAxes, ha="center",
             va="top", fontsize=7.0, color=REF)
fig.text(0.012, 0.452, "b", fontsize=10.5, fontweight="bold", va="top")

# ---------------- c ----------------
axc = fig.add_subplot(gs[2])
axc.set_xlim(0, 1)
axc.set_ylim(0, 1)
axc.axis("off")
for i in range(100):
    x = i / 100
    c = (0.42 * (1 - x) + 0.85 * x, 0.17 * (1 - x) + 0.37 * x,
         0.53 * (1 - x) + 0.01 * x)
    axc.axvspan(x, x + 0.012, ymin=0.46, ymax=0.80, color=c, lw=0)
axc.plot(0.135, 0.63, marker="s", ms=7, color=PURPLE, mec="white", mew=1.0)
axc.text(0.165, 0.63, "pan-FGFR class (pemi / erda / futi)", fontsize=7.5,
         va="center", ha="left", color=INK,
         bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.2))
axc.plot(0.815, 0.63, marker="D", ms=7, color=ORANGE, mec="white", mew=1.0)
axc.text(0.785, 0.63, "lirafugratinib (~250x FGFR1, ~5,000x FGFR4)",
         fontsize=7.5, va="center", ha="right", color=INK,
         bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.2))
axc.text(0.015, 0.16, "family-level binding (the approved standard)",
         fontsize=7.5, va="bottom", color=PURPLE)
axc.text(0.985, 0.16, "subtype-level selectivity (the open frontier)",
         fontsize=7.5, va="bottom", ha="right", color="#B34A00")
axc.text(0.004, 1.02, "c", transform=axc.transAxes, fontsize=10.5,
         fontweight="bold", va="bottom")

OUT = FIGS + "/fig_famdiff_landscape"
from pathlib import Path as _P; _P(OUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT + ".pdf", dpi=600)
fig.savefig(OUT + ".png", dpi=600)
print("saved", OUT)
