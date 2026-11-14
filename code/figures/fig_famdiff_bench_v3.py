# -*- coding: utf-8 -*-
"""FamDiff 主基准图 v3 —— 按 nature-figure-craft（Alto-R/nature-figure-craft）重制。

与 v2 的差别（每条都对应仓库的一条规则）：
- Step 0 落地字号：图以放置宽度绘制（\textwidth = 165.1 mm），正文 9.0 pt、
  刻度/轴标/图例 8.5 pt、面板字母 10.5 pt —— v2 的 6.3-8 pt 落地仅 6.1-7.7 pt。
- 面板字母：小写加粗无括号，transAxes 固定在左上角（不放标题里）；
  变量名单独居中于面板上方（style.md §2 允许的 annotation）。
- 单位负指数（style.md §3）：kcal mol$^{-1}$；↑/↓ 箭头撤掉，方向进 caption。
- 语义色字典（style.md §10）全论文一套：底座=紫系（arch 图 base #5B2C87 的
  淡色族）、FamDiff=#D95F02（论文变体色）；基线用明度阶梯 37/52/62/72 L*，
  palette_report 全对 ≥10 L*。
- 双通道编码（style.md §11）：四基线各配独立虚线样式，灰度印刷可辨。
- e 面板文字层全部撤出（Step 4）：参考带/参考线/均值短竖只画标记，
  身份由共享图例承载 —— 无旋转白底文字。
- 参考线规则（style.md §8）：细、虚、灰、zorder 低于数据。
- 诚实截顶保留：截断曲线顶端 ^ 记号（"mark the break explicitly"）。
数据/协议与 v2 完全一致（kde_data.json + baseline_kde CSV 自动升级）。
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))
from nature_style import apply_style, clean_axes, panel_letter, landed_report, \
    lighten, lightness   # noqa: E402  (CC-BY-4.0, Alto-R/nature-figure-craft)

KDE_JSON = FIG_DIR / "data" / "kde_data.json"
BENCH_JSON = FIG_DIR / "data" / "data_famdiff_bench.json"
# 逐分子基线 Vina：集群归档 baseline_sel 原始面板（模型 3D 构象 + 面板协议，
# 与 Table 3 完全同源；聚合复刻 baseline_sel_summary.py 过滤 = 完整四受体 + >=8 重原子，
# 四模型 mean-of-seed-means 与 Table 3 逐三位小数一致，含 MolCRAFT）。
# 旧 ETKDG 重对接件 baseline_kde_*_FGFR2.csv 经身份校验否决（构象源不同，均值偏正
# 0.66-0.99 kcal/mol，画进 e 面板会系统性矮化基线）——保留在盘上仅作审计痕迹。
BASELINE_CSV = {m: Path(f"./nonkinase_ctrl/"
                        f"results/baseline_panel_fgfr2_{m}.csv")
                for m in ("p2mol", "flowr", "diffsbdd", "molcraft")}
OUT_DIR = Path("outputs/figs")

D = json.load(open(KDE_JSON))
BENCH = {m["id"]: m for m in json.load(open(BENCH_JSON))["models"]}

MOLCRAFT_VINA = -7.44
LIRA_VINA = -10.07
APPR_LO, APPR_HI = -8.46, -7.56

# ------------------------------------------------ Step 0: placement & type (landed)
PLACED_MM = 165.1          # \textwidth = 6.5 in（article 11pt, margin=1in）
BODY, TICK, LETTER, NOTE = 9.0, 8.5, 10.5, 6.8   # 落地 pt
FIG_W_IN, FIG_H_IN = PLACED_MM / 25.4, 2.92

apply_style(body=BODY, tick=TICK)          # Arial / fonttype 42 / 0.6pt 规则线

# ------------------------------------------------ Step 2: semantic colour dict
BASE_HUE = "#5B2C87"                        # 论文级 base 紫（与 arch 图同源）
BASE_FILL = lighten(BASE_HUE, 0.86)
BASE_EDGE = lighten(BASE_HUE, 0.50)
COL = {                                     # 明度阶梯 ~37/54/59/67 L*
    "flowr":      "#3C5488",                # 深海军蓝
    "diffsbdd":   "#A1766A",                # 暖褐
    "p2mol":      "#00A087",                # 青
    "targetdiff": "#D489BE",                # 粉（加深一档保印刷对比）
}
DASH = {                                    # 双通道编码：色 + 线型（打印档距拉开）
    "p2mol":      "solid",
    "flowr":      (0, (4.5, 2.0)),
    "targetdiff": (0, (4.0, 1.6, 1.0, 1.6)),
    "diffsbdd":   (0, (0.5, 1.9)),          # 圆头真点线，与 dash-dot 拉开
}
DASH_CAP = {"diffsbdd": "round"}
FD_COLOR = "#D95F02"
APPR_BAND = "#7CA982"
REF_GREY = "#404040"

LABEL = {
    "base":       "TargetDiff-FGFR2 (base)",
    "p2mol":      "Pocket2Mol",
    "flowr":      "FLOWR",
    "targetdiff": "TargetDiff",
    "diffsbdd":   "DiffSBDD",
    "molcraft":   "MolCRAFT",
    "famdiff":    "FamDiff-label (ours)",
    "approved":   "Approved pan-FGFR",
    "lira":       "Lirafugratinib",
}

print("palette check (baselines, qualitative):")
for k, c in COL.items():
    print(f"  {k:11s} {c}  L*={lightness(c):5.1f}")

N_SUB, GRID = 5000, 420
rng = np.random.default_rng(0)
LINE_MODELS = ["p2mol", "flowr", "targetdiff", "diffsbdd"]


def series(model, metric):
    a = np.asarray(D[model].get(metric, []), dtype=float)
    return a[np.isfinite(a)]


def kde_mult(arrs, lo, hi):
    dens = []
    sub = []
    for a in arrs:
        if a.size > N_SUB:
            a = a[rng.choice(a.size, N_SUB, replace=False)]
        sub.append(a)
    grid = np.linspace(lo, hi, GRID)
    for a in sub:
        dens.append(gaussian_kde(a)(grid))
    return grid, dens


def pooled_domain(arrs, lo_pct=0.5, hi_pct=99.2, pad_frac=0.03):
    allv = np.concatenate([a for a in arrs if a.size])
    allv = allv[np.isfinite(allv)]
    lo, hi = np.percentile(allv, lo_pct), np.percentile(allv, hi_pct)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    pad = pad_frac * (hi - lo)
    return lo - pad, hi + pad


def baseline_vina_arrays():
    """逐分子 Vina（面板协议 score 列，与 Table 3 同源聚合）。"""
    out = {}
    for m, p in BASELINE_CSV.items():
        if p.exists():
            vals = []
            with open(p) as f:
                for row in csv.DictReader(f):
                    try:
                        v = float(row.get("score", "nan"))
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(v) and -15 <= v < 0:
                        vals.append(v)
            out[m] = np.asarray(vals, float) if len(vals) >= 50 else None
        else:
            out[m] = None
    return out


B_VINA = baseline_vina_arrays()

# ------------------------------------------------ figure
fig, axes = plt.subplots(1, 5, figsize=(FIG_W_IN, FIG_H_IN))
fig.subplots_adjust(left=0.050, right=0.995, top=0.800, bottom=0.240, wspace=0.16)

PANELS = [  # (letter, variable label, metric, xticks, xlo, xhi, y_headroom)
    ("a", "QED",                        "qed",   [0.0, 0.5, 1.0], 0.0, 1.0, 1.06),
    ("b", "SA score",                   "sa",    None, None, None, 1.06),
    ("c", "cLogP",                      "clogp", None, None, None, 1.06),
    ("d", "Molecular\nweight (Da)",     "mw",    None, None, None, 1.06),
    ("e", "FGFR2 Vina\n(kcal mol$^{-1}$)", "vina", [-12, -8, -4], -14.0, -2.0, 1.28),
]

for ax, (letter, vlabel, metric, xticks, xlo, xhi, headroom) in zip(axes, PANELS):
    if metric == "vina":
        arrs = {"base": series("base", "vina")}
        for m in LINE_MODELS + ["molcraft"]:
            a = B_VINA.get(m)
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
        if metric == "qed":
            lo, hi = max(lo, -0.02), min(hi, 1.02)

    span = hi - lo
    grid, dens = kde_mult(live, lo - 0.12 * span, hi + 0.12 * span)
    keys = [k for k, a in arrs.items() if a is not None and a.size]
    dens_of = dict(zip(keys, dens))

    # 底座参考带（论文紫的淡色族；被线覆盖时靠描边仍可定位）
    if "base" in dens_of:
        ax.fill_between(grid, 0, dens_of["base"], facecolor=BASE_FILL,
                        edgecolor=BASE_EDGE, lw=0.6, zorder=1.5)
    # 基线：色 + 线型双通道，退居背景；MolCRAFT=灰长划-点（与海军均匀虚线、
    # 粉密点划三重节奏互异，拥挤区可辨）
    if metric == "vina" and "molcraft" in dens_of:
        ax.plot(grid, dens_of["molcraft"], color="#4A4A4A", lw=1.3,
                linestyle=(0, (6.5, 2.0, 1.0, 2.0)), zorder=3,
                solid_joinstyle="round")
    for m in LINE_MODELS:
        if m in dens_of:
            ax.plot(grid, dens_of[m], color=COL[m], lw=1.15,
                    linestyle=DASH[m], zorder=3, solid_joinstyle="round",
                    **({"dash_capstyle": DASH_CAP[m]} if m in DASH_CAP else {}))
    # FamDiff-label：唯一加粗带标记实线
    markev = max(1, GRID // 9)
    ax.plot(grid, dens_of["famdiff"], color=FD_COLOR, lw=2.1, zorder=4,
            marker="o", ms=3.0, markevery=markev, markerfacecolor=FD_COLOR,
            markeredgecolor="white", markeredgewidth=0.5, solid_joinstyle="round")

    # 诚实截顶：峰值 >3x 次峰时截到 2.4x；任何曲线触顶（>0.97x 上限）都在
    # 框外上方加 ^ 记号（"mark the break explicitly"）
    peaks = sorted(float(d.max()) for d in dens)
    ymax = peaks[-1]
    capped = len(peaks) >= 2 and peaks[-1] > 3.0 * peaks[-2]
    if capped:
        ymax = 2.4 * peaks[-2]
    ylim_top = headroom * ymax
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, ylim_top)
    for key in list(dens_of):
        y = dens_of[key]
        if float(y.max()) > 0.97 * ylim_top:
            xc = grid[int(np.argmax(y))]
            cc = BASE_EDGE if key == "base" else (
                FD_COLOR if key == "famdiff" else (
                    "#555555" if key == "molcraft" else COL[key]))
            ax.plot([xc], [ylim_top * 1.012], marker="^", ms=3.2, mew=0,
                    color=cc, zorder=5, clip_on=False)

    if xticks is not None:
        ax.set_xticks(xticks)
    else:
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_yticks([])                            # 密度轴逐面板异标尺 → 不标刻度
    clean_axes(ax, grid_axis=None, box=True)      # 密度面板：无网格，细全框
    panel_letter(ax, letter, x=-0.24, y=1.17, size=LETTER)
    ax.set_title(vlabel, fontsize=BODY, pad=6.0,  # 变量名 annotation（style §2）
                 linespacing=1.15)

# ------------------------------------------------ panel e: reference marks only
axe = axes[4]
axe.axvspan(APPR_LO, APPR_HI, color=APPR_BAND, alpha=0.22, lw=0, zorder=1.2)
axe.axvline(LIRA_VINA, color=REF_GREY, lw=0.8, ls=(0, (4, 2.5)), zorder=2.2)

axes[0].set_ylabel("Density", fontsize=TICK, labelpad=2.0)

# ------------------------------------------------ shared legend（frameless, 手排两行）
h1 = [Patch(fc=BASE_FILL, ec=BASE_EDGE, lw=0.6)]
h1 += [Line2D([], [], color=COL[m], lw=1.3, linestyle=DASH[m],
              **({"dash_capstyle": DASH_CAP[m]} if m in DASH_CAP else {}))
       for m in LINE_MODELS]
l1 = [LABEL["base"]] + [LABEL[m] for m in LINE_MODELS]
h2 = [Line2D([], [], color="#4A4A4A", lw=1.3, linestyle=(0, (6.5, 2.0, 1.0, 2.0))),
      Line2D([], [], color=FD_COLOR, lw=2.1, marker="o", ms=3.2,
             markerfacecolor=FD_COLOR, markeredgecolor="white",
             markeredgewidth=0.5),
      Patch(fc=APPR_BAND, alpha=0.45),
      Line2D([], [], color=REF_GREY, lw=0.8, ls=(0, (4, 2.5)))]
l2 = ["MolCRAFT", LABEL["famdiff"], LABEL["approved"], LABEL["lira"]]

LEG_KW = dict(frameon=False, fontsize=8.0, handlelength=1.5,
              handletextpad=0.5, columnspacing=1.1, borderaxespad=0.0)
fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.527, 0.058), ncol=5, **LEG_KW)
fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=4, **LEG_KW)

# ------------------------------------------------ export + landed-size audit
OUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_DIR / "fig_famdiff_bench_v3.pdf")
fig.savefig(OUT_DIR / "fig_famdiff_bench_v3.png")
print("saved:", OUT_DIR / "fig_famdiff_bench_v3.pdf")
landed_report(fig, PLACED_MM)

for m in LINE_MODELS + ["molcraft"]:   # 四基线全为同协议面板 KDE 线
    if B_VINA.get(m) is not None:
        src = "KDE line (baseline_sel panel CSV, Table-3 protocol)"
    elif m == "targetdiff":
        src = "absent (appears only in panels a-d)"
    else:
        src = "MISSING panel CSV - fallback would be mean marker"
    print(f"  vina[{m:10s}] -> {src}")
