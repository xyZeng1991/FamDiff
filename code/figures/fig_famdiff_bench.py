# -*- coding: utf-8 -*-
"""FamDiff 大图：改进型号 × 基线性能对比。
数据源 data_famdiff_bench.json（全部数字注明口径与出处，不在脚本手抄统计量）。
已绘：QED / SA(Ertl) / diversity / validity / FGFR2 对接（面板协议）五面板，
ours 高亮 coral，公开基线 blue，底座 grey；pending 项到位后填 JSON 即自动入图。
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

HERE = Path(__file__).parent
D = json.load(open(HERE / "data" / "data_famdiff_bench.json"))
models = [m for m in D["models"] if m.get("status") != "pending"]

INK = "#000000"; BLUE = "#3C5488"; CORAL = "#D95F02"; GREY = "#8491B4"
KIND_COLOR = {"public-baseline": BLUE, "ours-base": GREY, "ours-variant": CORAL}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

def panel(ax, key, sd_key, title, ylabel, higher_better=True, note=None, labels_mode="h"):
    xs, ys, es, cs, labels = [], [], [], [], []
    for i, m in enumerate(models):
        v = m.get(key)
        if v is None:
            continue
        xs.append(len(xs)); ys.append(v)
        es.append(m.get(sd_key) or 0)
        cs.append(KIND_COLOR[m["kind"]]); labels.append(m["label"])
    bars = ax.bar(xs, ys, width=0.62, color=cs, zorder=3,
                  yerr=[e if e else 0 for e in es], error_kw=dict(lw=0.8, capsize=2.2, zorder=4))
    for x, y, e in zip(xs, ys, es):
        if labels_mode is None:
            continue
        if labels_mode == "top":
            # 负值条面板：数值竖排放在面板顶部空带（bars 从 0 向下）
            ax.annotate(f"{y:.3f}" if abs(y) < 10 else f"{y:.2f}",
                        xy=(x, 0.985), xycoords=("data", "axes fraction"),
                        ha="center", va="top", rotation=90, fontsize=5.6,
                        zorder=7,
                        bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.8))
            continue
        if labels_mode == "bottom":
            # 正值条面板：扩出零线下空带，数值竖排自零线向下长（标题/条/误差帽互不扰）
            ymax = max(ys) if ys else 1
            ax.set_ylim(bottom=-0.28 * ymax)
            ax.annotate(f"{y:.3f}" if abs(y) < 10 else f"{y:.2f}",
                        xy=(x, -0.02 * ymax), xycoords="data",
                        ha="center", va="top", rotation=90, fontsize=5.6,
                        zorder=7,
                        bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.8))
            continue
        stag = 0.045 * (max(abs(min(ys)), abs(max(ys))) if ys else 1) if x % 2 else 0.0
        ax.text(x, (y - e - abs(y) * 0.03 - stag) if (y < 0) else (y + e + abs(y) * 0.03 + stag),
                f"{y:.3f}" if abs(y) < 10 else f"{y:.2f}",
                ha="center", va="top" if y < 0 else "bottom", fontsize=5.8, zorder=6,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
    short={"Pocket2Mol":"P2M","FLOWR":"FLOWR","MolCRAFT":"MCRAFT","DiffSBDD":"DSBD",
           "TargetDiff-FGFR2 (base, ours)":"TD-base","FamDiff-label (B1)":"FD-label",
           "FamDiff-ctx (v3)":"FD-ctx","FamDiff-FiLM (v2)":"FD-FiLM","FamDiff-add (v1)":"FD-add"}
    ax.set_xticks(xs)
    ax.set_xticklabels([short.get(l,l) for l in labels], fontsize=6.2, rotation=35,
                       ha="right", rotation_mode="anchor")
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_ylabel(ylabel, fontsize=7.5)
    if note:
        if labels_mode == "top":   # 顶部空带被竖排数值占用 → 注记放左下（P2M 短条下方空区）
            ax.text(0.04, 0.05, note, transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=5.4, color="#444444",
                    style="italic", zorder=7,
                    bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.4))
        else:
            ax.text(0.97, 0.05, note, transform=ax.transAxes,
                    ha="right", va="bottom",
                    fontsize=5.4, color="#444444", style="italic", zorder=7,
                    bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.4))
    ax.axhline(0, color="k", lw=0.7, zorder=2)

fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.4))
fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.10, wspace=0.34, hspace=0.42)

panel(axes[0, 0], "qed", "qed_sd", "a  Drug-likeness (QED)", "QED $\\uparrow$", labels_mode="bottom")
panel(axes[0, 1], "sa", "sa_sd", "b  Synthetic accessibility (Ertl SA)", "SA (lower = easier)", labels_mode="bottom")
panel(axes[0, 2], "div", "div_sd", "c  Internal diversity", "Tanimoto diversity $\\uparrow$", labels_mode="bottom")
panel(axes[1, 0], "validity", None, "d  Validity", "fraction valid", labels_mode=None)
panel(axes[1, 1], "dock_panel_f2", "dock_panel_f2_sd", "e  FGFR2 docking (panel protocol)", "Vina score",
      note="Vina ex=4, minimized pose", labels_mode="top")

axd = axes[1, 1]
axd.axhspan(-8.458, -7.562, color="#7CA982", alpha=0.16, zorder=1)
axd.axhline(-10.072, color="#525252", lw=0.8, ls=(0, (4, 3)), zorder=2)
axd.set_ylim(bottom=-10.75)
axd.text(0.03, -7.90, "approved pan-FGFR", transform=axd.get_yaxis_transform(),
         ha="left", va="center", fontsize=5.2, color="#2F5D3A", zorder=6,
         bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
axd.text(0.985, -9.55, "lirafugratinib (FGFR2-selective)", transform=axd.get_yaxis_transform(),
         ha="right", va="bottom", fontsize=5.2, color="#525252", zorder=6,
         bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
panel(axes[1, 2], None, None, "f  Legend", "")

ax = axes[1, 2]
ax.axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc=GREY),
           plt.Rectangle((0, 0), 1, 1, fc=CORAL)]
ax.legend(handles, ["public baselines (3 seeds)", "TD-FGFR2 base (ours, 3 seeds)",
                    "FamDiff variants (ours, 1 seed)"],
          loc="upper center", fontsize=6.2, frameon=False, handlelength=1.2,
          bbox_to_anchor=(0.5, 0.98))
ax.text(0.5, 0.44, "Codes: P2M Pocket2Mol; DSBD DiffSBDD;\n"
        "TD-base TargetDiff-FGFR2 (unconditioned);\n"
        "FD-add/-FiLM/-ctx/-label = FamDiff variants",
        transform=ax.transAxes, ha="center", va="top", fontsize=5.6, color="#555555",
        zorder=6, bbox=dict(fc="white", ec="none", alpha=1.0, pad=2.0))
ax.text(0.5, 0.06, "TD-base SA is normalized (not comparable, panel b);\n"
        "validity: TD-base reports the complete-molecule rate.\n"
        "Docking: Vina ex=4, minimized pose, valid rows only.",
        transform=ax.transAxes, ha="center", fontsize=5.6, color="#888888", style="italic")

outdir = Path("outputs/figs")
outdir.mkdir(parents=True, exist_ok=True)
fig.savefig(outdir / "fig_famdiff_bench.pdf")
fig.savefig(outdir / "fig_famdiff_bench.png")
print("saved", outdir / "fig_famdiff_bench.pdf")
