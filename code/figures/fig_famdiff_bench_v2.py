# -*- coding: utf-8 -*-
"""FamDiff 主基准图 v2（配色规范 A 节：KDE 密度阵列版，Buttenschoen Fig1 档次）。

设计（与 main.tex 解耦，仅产出 PDF/PNG）：
- 6.75 x ~2.6 in 双栏横排，1 行 5 面板：a QED(↑) / b SA(↓) / c cLogP / d MW / e FGFR2 Vina(↓)
- 每面板：底座参考 base = 淡蓝 KDE 填充带（#C6DCEC）；4 基线 = 饱和色 KDE 线
  （Pocket2Mol 绿 / FLOWR 紫 / TargetDiff 粉 / DiffSBDD 棕）；
  FamDiff-label = 唯一加粗带标记线（深珊瑚 #D95F02，论文变体色）。
- e 面板加参考：approved pan-FGFR 药物带（淡绿 −8.46~−7.56）、lirafugratinib 灰虚线（−10.07）、
  MolCRAFT 均值虚线短竖（−7.44）；基线逐分子 Vina CSV 缺失 → 各自均值短竖标记。
- 禁：逐点数值标签、±SD 误差棒、竖网格、外框加粗、双 y 轴。图例在全部面板下方居中一行。
数据：data/kde_data.json（逐分子）；基线 Vina 均值取 data_famdiff_bench.json dock_panel_f2。
KDE：scipy gaussian_kde（>5000 点定长子样 rng(0)，Scott 带宽；x 域按 0.5-99.5 分位 + 5% 边距自适应）。
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

# ---------------------------------------------------------------- paths (fixed)
FIG_DIR = Path(__file__).resolve().parent / "data"
KDE_JSON = FIG_DIR / "kde_data.json"
BENCH_JSON = FIG_DIR / "data_famdiff_bench.json"          # baseline panel-Vina means
BASELINE_CSV = {m: Path(__file__).resolve().parents[2] /
                 f"data/nonkinase_ctrl/results/baseline_kde_{m}_FGFR2.csv"
                for m in ("p2mol", "flowr", "diffsbdd")}
OUT_DIR = Path("outputs/figs")

D = json.load(open(KDE_JSON))
BENCH = {m["id"]: m for m in json.load(open(BENCH_JSON))["models"]}

MOLCRAFT_VINA = -7.44          # Table 3 值；MolCRAFT 永远只有均值标记
LIRA_VINA = -10.07
APPR_LO, APPR_HI = -8.46, -7.56   # approved pan-FGFR 药物带

# ---------------------------------------------------------------- style tokens
BASE_FILL = "#C6DCEC"      # 参考带淡蓝（Buttenschoen Fig1 DrugBank）
COL = {
    "p2mol":      "#32A232",   # 绿
    "flowr":      "#9372B2",   # 紫
    "targetdiff": "#E37AC3",   # 粉（generic TargetDiff）
    "diffsbdd":   "#845B53",   # 棕
}
FD_COLOR = "#D95F02"        # FamDiff-label 深珊瑚（论文变体色）
APPR_BAND = "#7CA982"       # approved pan-FGFR 淡绿
LIRA_GREY = "#525252"
MC_GREY = "#555555"

LABEL = {
    "base":       "TD-FGFR2 base (ref.)",
    "p2mol":      "Pocket2Mol",
    "flowr":      "FLOWR",
    "targetdiff": "TargetDiff",
    "diffsbdd":   "DiffSBDD",
    "molcraft":   "MolCRAFT (mean)",
    "famdiff":    "FamDiff-label (ours)",
}

plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 7,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.linewidth": 0.55,
    "figure.dpi": 300, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

N_SUB = 5000          # KDE 估计子样上限（确定论 rng）
GRID = 420            # KDE 求值网格点数

rng = np.random.default_rng(0)

LINE_MODELS = ["p2mol", "flowr", "targetdiff", "diffsbdd"]


def series(model, metric):
    a = np.asarray(D[model].get(metric, []), dtype=float)
    return a[np.isfinite(a)]


def kde_mult(arrs, lo, hi):
    """多条 KDE：>N_SUB 定长抽样（rng 全局）→ Scott 带宽 → 共享网格密度。"""
    dens, sub = [], []
    for a in arrs:
        if a.size > N_SUB:
            a = a[rng.choice(a.size, N_SUB, replace=False)]
        sub.append(a)
    grid = np.linspace(lo, hi, GRID)
    for a in sub:
        dens.append(gaussian_kde(a)(grid))
    return grid, dens


def pooled_domain(arrs, lo_pct=0.5, hi_pct=99.5, pad_frac=0.05):
    """稳健自适应 x 域：合池 0.5-99.5 分位 + 5% 边距（防离群点压扁主体分布）。"""
    if not arrs:
        return 0.0, 1.0
    allv = np.concatenate(arrs)
    allv = allv[np.isfinite(allv)]
    lo, hi = np.percentile(allv, lo_pct), np.percentile(allv, hi_pct)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    pad = pad_frac * (hi - lo)
    return lo - pad, hi + pad


def baseline_vina_arrays():
    """逐分子 Vina：baseline_kde CSV 存在则读 minimize 列；否则 None（退化均值标记）。"""
    out = {}
    for m, p in BASELINE_CSV.items():
        if p.exists():
            vals = []
            with open(p) as f:
                for row in csv.DictReader(f):
                    try:
                        v = float(row.get("minimize", "nan"))
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(v) and -15 <= v < 0:
                        vals.append(v)
            out[m] = np.asarray(vals, float) if len(vals) >= 50 else None
        else:
            out[m] = None
    return out


B_VINA = baseline_vina_arrays()

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 5, figsize=(6.75, 2.60))
fig.subplots_adjust(left=0.056, right=0.993, top=0.895, bottom=0.250, wspace=0.13)

PANELS = [  # (letter, title, metric, xticks, xlo, xhi, y_headroom)
    ("a", "QED (↑)",   "qed",   [0.0, 0.5, 1.0], 0.0, 1.0, 1.06),
    ("b", "SA (↓)",    "sa",    None, None, None, 1.06),
    ("c", "cLogP",     "clogp", None, None, None, 1.06),
    ("d", "MW (Da)",   "mw",    None, None, None, 1.06),
    ("e", "Vina (↓)",  "vina",  [-12, -8, -4], -14.0, -2.0, 1.30),
]

for ax, (letter, title, metric, xticks, xlo, xhi, headroom) in zip(axes, PANELS):
    if metric == "vina":
        arrs = {"base": series("base", "vina")}
        for m in LINE_MODELS:
            a = B_VINA.get(m)                     # 仅 p2mol/flowr/diffsbdd 有 CSV 约定
            arrs[m] = a if a is not None and a.size else None
        arrs["famdiff"] = series("famdiff_label", "vina")
        live = [a for a in arrs.values() if a is not None and a.size]
        lo, hi = xlo, xhi
    else:
        arrs = {m: series(m, metric) for m in LINE_MODELS}
        arrs["base"] = series("base", metric)
        arrs["famdiff"] = series("famdiff_label", metric)
        live = list(arrs.values())
        lo, hi = pooled_domain(live)
        if metric == "qed":                       # 有界量 clamp
            lo, hi = max(lo, -0.02), min(hi, 1.02)

    span = hi - lo
    grid, dens = kde_mult(live, lo - 0.12 * span, hi + 0.12 * span)
    # 对齐回各序列（live 顺序 = arrs 值顺序中非空者）
    keys = [k for k, a in arrs.items() if a is not None and a.size]
    dens_of = dict(zip(keys, dens))

    # 底座参考带（淡填充 + 发丝描边，保证被线覆盖时仍可定位）
    if "base" in dens_of:
        ax.fill_between(grid, 0, dens_of["base"], facecolor=BASE_FILL, alpha=0.70,
                        edgecolor="#9CC4DE", lw=0.6, zorder=1.5)
    # 基线线
    for m in LINE_MODELS:
        if m in dens_of:
            ax.plot(grid, dens_of[m], color=COL[m], lw=1.0, zorder=3,
                    solid_joinstyle="round")
    # FamDiff-label：唯一加粗带标记线
    markev = max(1, GRID // 9)
    ax.plot(grid, dens_of["famdiff"], color=FD_COLOR, lw=1.8, zorder=4,
            marker="o", ms=2.6, markevery=markev, markerfacecolor=FD_COLOR,
            markeredgecolor="white", markeredgewidth=0.5, solid_joinstyle="round")

    # y 域：诚实全标尺；仅当最高峰 >3 倍次高峰（如 p2mol 的窄尖峰）时截顶到
    # 2.4x 次高峰，避免其余 5 条分布被压成贴地平线；被截曲线顶端加 ^ 提示
    peaks = sorted(float(d.max()) for d in dens)
    ymax = peaks[-1]
    capped = len(peaks) >= 2 and peaks[-1] > 3.0 * peaks[-2]
    if capped:
        ymax = 2.4 * peaks[-2]
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, headroom * ymax)
    if capped:  # 截顶提示箭头（同线色，贴上边框）
        ytop = 1.035 * ymax
        for key in list(dens_of):
            y = dens_of[key]
            if float(y.max()) > 1.06 * ymax:
                xc = grid[int(np.argmax(y))]
                cc = BASE_FILL if key == "base" else (FD_COLOR if key == "famdiff" else COL[key])
                ax.plot([xc], [ytop], marker="^", ms=3.0, mew=0,
                        color=cc, zorder=5, clip_on=False)
    if xticks is not None:
        ax.set_xticks(xticks)
    else:
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(plt.MaxNLocator(2, prune="lower"))
    ax.tick_params(length=2.2, width=0.55, pad=1.6)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_color("#444444")
    ax.set_title(rf"$\bf{{{letter}}}$  {title}", fontsize=8, pad=2.5)

# ---------------------------------------------------------------- panel e extras
axe = axes[4]
tf = axe.get_xaxis_transform()          # x=data, y=axes-fraction

# approved pan-FGFR 药物带（淡绿）；标签在带内下半部（压淡蓝填充，经检验不遮 KDE 线）
axe.axvspan(APPR_LO, APPR_HI, color=APPR_BAND, alpha=0.20, lw=0, zorder=1.2)
axe.text(-8.38, 0.25, "approved pan-FGFR", rotation=90, ha="center", va="center",
         fontsize=6.0, color="#2F5D3A", zorder=5, transform=tf,
         bbox=dict(fc="white", ec="none", alpha=0.80, pad=0.4))

# lirafugratinib 灰虚线；标签放在线左侧的空旷尾区（不与虚线相交）
axe.axvline(LIRA_VINA, color=LIRA_GREY, lw=0.9, ls=(0, (4, 2.5)), zorder=2.2)
axe.text(-11.05, 0.72, "lirafugratinib", rotation=90, ha="center", va="center",
         fontsize=6.0, color=LIRA_GREY, zorder=5, transform=tf,
         bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.7))

# MolCRAFT：均值虚线短竖（顶层带）+ 右侧空区竖排小字 + 发丝虚引导线
axe.plot([MOLCRAFT_VINA, MOLCRAFT_VINA], [0.90, 1.00], color=MC_GREY, lw=1.1,
         ls=(0, (2.5, 1.8)), zorder=4.5, transform=tf)
axe.text(-6.28, 0.765, "MolCRAFT", rotation=90, ha="center", va="center",
         fontsize=5.8, color=MC_GREY, zorder=5, transform=tf,
         bbox=dict(fc="white", ec="none", alpha=0.80, pad=0.4))
axe.plot([-7.44, -6.62], [0.895, 0.80], color=MC_GREY, lw=0.5,
         ls=(0, (1, 2)), alpha=0.85, zorder=4.4, transform=tf)

# 基线均值短竖标记（CSV 缺失时）；错层避让，全部不触 KDE 线
TICK_BANDS = {"p2mol": (0.88, 0.98), "flowr": (0.76, 0.87), "diffsbdd": (0.88, 0.98)}
for m, (y0, y1) in TICK_BANDS.items():
    if B_VINA[m] is None:                       # 有 CSV 则已画 KDE 线，无需均值标记
        mu = BENCH[m]["dock_panel_f2"]
        axe.plot([mu, mu], [y0, y1], color=COL[m], lw=2.0,
                 solid_capstyle="butt", zorder=4.5, transform=tf)

axe.set_xlabel("FGFR2 Vina score\n(more negative = better)", fontsize=6.5,
               labelpad=1.5, linespacing=1.3)
axes[0].set_ylabel("Density", fontsize=6.8)

# ---------------------------------------------------------------- legend (one row below all panels)
handles = [Patch(fc=BASE_FILL, alpha=0.75)]
handles += [Line2D([], [], color=COL[m], lw=1.0) for m in LINE_MODELS]
handles += [Line2D([], [], color=MC_GREY, lw=1.1, ls=(0, (2.5, 1.8))),
            Line2D([], [], color=FD_COLOR, lw=1.8, marker="o", ms=3.0,
                   markerfacecolor=FD_COLOR, markeredgecolor="white",
                   markeredgewidth=0.5)]
labels = [LABEL["base"]] + [LABEL[m] for m in LINE_MODELS] + \
         [LABEL["molcraft"], LABEL["famdiff"]]

fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5225, 0.008),
           ncol=7, frameon=False, fontsize=6.3, handlelength=1.35,
           handletextpad=0.5, columnspacing=0.85, borderaxespad=0.0)

# ---------------------------------------------------------------- save
OUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_DIR / "fig_famdiff_bench_v2.pdf")
fig.savefig(OUT_DIR / "fig_famdiff_bench_v2.png")
print("saved:", OUT_DIR / "fig_famdiff_bench_v2.pdf")

# 数据状态汇报
for m in LINE_MODELS + ["molcraft"]:
    if B_VINA.get(m) is not None:
        src = "KDE line (baseline_kde CSV)"
    elif m == "targetdiff":
        src = "absent (no CSV slot, no panel mean; appears only in panels a-d)"
    elif m == "molcraft":
        src = f"mean marker ({MOLCRAFT_VINA}, Table 3)"
    else:
        src = f"mean marker ({BENCH[m]['dock_panel_f2']})"
    print(f"  vina[{m:10s}] -> {src}")
