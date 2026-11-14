# -*- coding: utf-8 -*-
"""共享图风格：ACS 双栏期刊（JCIM 等）。
单栏 3.25 in、双栏 6.75 in；字号 7-8pt；色盲友好 Okabe-Ito。
所有数字一律从数据文件/已归档记录表格读取，不在脚本里手抄统计量。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Okabe-Ito 色盲友好
# NPG（Nature Publishing Group）配色；同键名向后兼容旧脚本
OI = {
    "black": "#000000", "orange": "#E64B35", "coral": "#D95F02",
    "sky": "#4DBBD5", "green": "#00A087", "yellow": "#F39B7F",
    "blue": "#2B5C8F", "vermilion": "#00A087", "purple": "#8491B4",
    "grey": "#808080", "brown": "#7E6148",
}
VENDOR = OI["orange"]     # backbone 臂（NPG 红）
S2024 = OI["blue"]        # FT 臂（NPG 深蓝）
ACCENT = OI["vermilion"]  # 强调/反转（NPG 青）

SINGLE_COL = 3.25   # in
DOUBLE_COL = 6.75   # in

def setup():
    plt.rcParams.update({
        "font.family": "Arial",
        # mathtext 必须与正文同字面（nature-figure-craft style.md §3），
        # 否则 $\oplus$ 等以 DejaVu 嵌入，与 Arial 并排可见地不匹配
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 2.8,
        "xtick.direction": "out",
        "ytick.major.size": 2.8,
        "ytick.direction": "out",
        "lines.linewidth": 1.2,
        "lines.markersize": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

ROOT = Path(__file__).resolve().parent          # code/figures
DATA = ROOT.parent.parent / "data"              # repository data/ root

def save(fig, name, sub="outputs", dpi=None):
    """同时存 PDF（投稿）与 PNG（快速预览）。

    dpi：PDF 内位图的重采样分辨率（默认 300；含位图插图的图建议 600，
    否则 imshow 内容会被压到 300 dpi 以下看起来发虚）。
    """
    outdir = ROOT / sub / "figs"
    outdir.mkdir(parents=True, exist_ok=True)
    if dpi:
        fig.savefig(outdir / f"{name}.pdf", dpi=dpi)
        fig.savefig(outdir / f"{name}.png", dpi=dpi)
    else:
        fig.savefig(outdir / f"{name}.pdf")
        fig.savefig(outdir / f"{name}.png")
    plt.close(fig)
    print("saved", outdir / f"{name}.pdf")
