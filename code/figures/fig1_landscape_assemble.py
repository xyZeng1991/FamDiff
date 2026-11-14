# -*- coding: utf-8 -*-
"""Fig 1 拼版：FGFR 家族全景与药物锚（三面板，165 mm 放置宽）。

a  PyMOL 四受体叠合（panel_a_v9_crop.png，生成器 fig1_landscape_panelA.pml）
b  四药 2D 结构 2×2 + 脚本层文字（mol_*.png 由 RDKit 渲染，弹头高亮）
c  选择性光谱条

文字全部在脚本层（不烘进位图）：正文字号 8，注释 7，面板字母 10.5 加粗。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
from PIL import Image

PURPLE = "#5B2C87"
ORANGE = "#D95F02"
INK = "#303030"
REF = "#404040"

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})

ASSETS = Path(__file__).resolve().parent / "assets"
A = str(ASSETS / "panel_a_v11_crop.png")
MOLS = [(str(ASSETS / "mol_pemigatinib.png"), "Pemigatinib", "pan-FGFR (approved)"),
        (str(ASSETS / "mol_erdafitinib.png"), "Erdafitinib", "pan-FGFR (approved)"),
        (str(ASSETS / "mol_futibatinib.png"), "Futibatinib", "pan-FGFR, covalent (approved)"),
        (str(ASSETS / "mol_lirafugratinib.png"), "Lirafugratinib",
         "FGFR2-selective, covalent")]

fig = plt.figure(figsize=(6.50, 6.85), dpi=600)
gs = fig.add_gridspec(3, 1, height_ratios=[2.05, 2.05, 0.34],
                      left=0.015, right=0.985, top=0.985, bottom=0.012,
                      hspace=0.05)

# ---------------- a ----------------
axa = fig.add_subplot(gs[0])
axa.axis("off")
axa.imshow(mpimg.imread(A))
axa.text(0.008, 0.975, "a", transform=axa.transAxes, fontsize=10.5,
         fontweight="bold", va="top")
from matplotlib.lines import Line2D
axa.legend(handles=[
    Line2D([], [], color="#7b4fa8", lw=6, label="FGFR2"),
    Line2D([], [], color="#4A7EBB", lw=5, label="FGFR1"),
    Line2D([], [], color="#37A05A", lw=5, label="FGFR3"),
    Line2D([], [], color="#C97B29", lw=5, label="FGFR4"),
    Line2D([], [], marker="_", ls="none", ms=11, color=ORANGE, mec=ORANGE,
           label="C491 (P-loop, covalent anchor)"),
    Line2D([], [], marker="s", ls="none", ms=7, color="#1f9ec9",
           label="N549 (molecular brake)"),
    Line2D([], [], marker="s", ls="none", ms=7, color="#2e9e77",
           label="A567 (hinge)")],
    loc="upper right", fontsize=7.0, frameon=True, framealpha=0.93,
    edgecolor="#d5d5d5", borderpad=0.65, handlelength=1.3,
    labelspacing=0.45)

# ---------------- b ----------------
sub = gs[1].subgridspec(4, 2, height_ratios=[1, 0.20, 1, 0.20],
                        hspace=0.04, wspace=0.10)
for k, (fn, name, note) in enumerate(MOLS):
    row = 0 if k < 2 else 2
    col = k % 2
    ax = fig.add_subplot(sub[row, col])
    ax.axis("off")
    ax.imshow(mpimg.imread("../assets/" + fn))
    axt = fig.add_subplot(sub[row + 1, col])
    axt.axis("off")
    axt.text(0.5, 0.92, name, transform=axt.transAxes, ha="center",
             va="top", fontsize=8.0, fontweight="bold", color=INK)
    axt.text(0.5, 0.42, note, transform=axt.transAxes, ha="center",
             va="top", fontsize=7.0, color=REF)
fig.text(0.012, 0.465, "b", fontsize=10.5, fontweight="bold", va="top")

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

OUT = str(Path(__file__).resolve().parent / "outputs/figs/fig_famdiff_landscape")
from pathlib import Path as _P; _P(OUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT + ".pdf", dpi=600)
fig.savefig(OUT + ".png", dpi=600)
print("saved", OUT)
