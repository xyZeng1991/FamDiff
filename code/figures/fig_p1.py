# -*- coding: utf-8 -*-
"""论文（阴性结果审计手稿）全部在用图表 —— 本项目 JCIM 风格重制。

输出：audit_figs/（figstyle）
      （每张 PDF 矢量投稿版 + PNG 预览版，命名与原图相同）

数据出处（数字一律原样转录 / 直读数据文件，禁止重算统计量）：
  fig1_overview          概念图。panel b 的 p 值与 panel c 的 I_L/H 数字：
                         原脚本 figures/scripts/fig1_overview.py + FIGURES.md 图注；
                         panel c 化学类 I_L/H 0.64±0.19 (logistic) / 0.81±0.13 (MLP)
                         转录自《全稿_v1_2026-09-23.md》 层级读数表 
                         （panel c 原脚本旧值 ≈0.75 系单种子 chem_binary_from_dump，
                          按 FIGURES.md 图注/正文表  更新为 3 种子 mean±std）。
  fig2_three_generation  原脚本 figures/scripts/fig2_three_generation.py 硬编码：
                         p=0.5527/0.6446/0.9576，n=1408/1357/1464；v2 bypass
                         watermark 0.0226 Å；v3 0.06–0.13 Å（2.7–5.7×）；
                         9k 尾峰 0.157 Å（7.0×）——FIGURES.md 图注原文。
  fig3_mi_hierarchy      化学类 0.64±0.19 / 0.81±0.13：全稿  表 ；
                         激酶类 0.35 / 0.22 直读 G6/probe_dump/mi_fano_from_g5.json
                         summary（T2pb logistic 0.3528 / mlp 0.2249，即正文 0.22–0.35）；
                         subtype 判据 G6/undecidability/undecidability_summary.json
                         + cluster_degeneracy.json（原脚本 G6/fig_mi_hierarchy.py、
                         G6/t2_undecidable.py 的数据逻辑）。
  fig5_toy_budget        G6/toy/toy_budget.json（G6/t1_toy_budget.py 原始输出，逐值直读）。
  fig4_undecidability    G6/undecidability/cp_best_case_widths.csv + mde_curves.csv +
                         undecidability_summary.json（G6/t2_undecidable.py 原始输出）。
  fig1_sextet_sel (SI S1) eval/selectivity_main_table.md 主表（终版
                         v1.0，mean 形为官方口径；lira 哨兵 −0.917 max 形）。
  fig2_posebusters_sixway (SI S2) 五池直读 eval/g4_posebusters_baselines_
                         summary.json；armC Top-30 直读 g4_posebusters_results{,_relaxed}
                         .json（37.5% / 78.0%，与 the archived PoseBusters note 一致）。
  fig3_fep_boundary (SI S3) eval/FEP_calib_report_2026-09-17.md §1 判决表
                         （pemi −2.5→−3.48±0.42；incb −2.2→+1.48±0.22；azd +1.6→
                         −4.23±0.91；全局 RMSE 2.69 > 1.5）与 §8.1 hinge 敏感性
                         （post-hoc ΔΔG = −1.87，2H −1.78；判决不变）。

2026-10-28 扩充轮（5 主图 → 10 主图 + TOC graphic）。新增 6 图数字出处
（全部直录 main.tex 正文，括注行号为 2026-10-28 版 main.tex）：
  fig_four_routes       四路线 p：Abstract L31-36 / L530-532（0.5527/0.6446/
                         0.9576/0.4449）；n：L217/L230/L241/L517（1408/1357/
                         1464/1408）；α*=0.017 L203；watermark 0.0226 L238；
                         v3 divergence 0.06–0.13（2.7–5.7×）+ 9k 尾峰 0.157（7.0×）
                         L238-240；labels divergence 0.002–0.0075（12k 起）L518-519；
                         v1 未接通 L219-221。
  fig_v2_shortcut       训练侧健康：L_neg 0.155@134k、负类准确率 0.91（L224-226）；
                         z⁻ 漂移 −218@90k → −482@100k → −945@134k（L227-228）；
                         shortcut 定性 L228-231；p=0.6446 L230。
  fig_graded_ladder     化学类 recall 0.95–1.00（L329-330）；TK/ST 0.840±0.032 /
                         0.763±0.069、chance 0.50、CI 下界 0.632/0.592（L331-334）；
                         描述符对照 0.627/0.556（L336-337）；subtype 不可测 L338-339
                         + L470-492 三条理由；Pocket2Mol 复现 6/6、chemical 0.35–0.41
                         vs kinase 0.17–0.27（L343-347）。
  fig_fiveway_profile   五模型 mean-form Sel ± std + per-seed（Table 2 L590-608）；
                         Welch q=0.048×3 / 0.067（L570-573）；lirafugratinib 哨兵
                         −0.917（max form，L856-857）；方向约定 L199-200。
  fig_covalent          band 占据率 96.7% C491 vs 92–93% decoy、band 1.7–2.1 Å、
                         150 对化合物 / 900 docks 零失败（L637-642）；E=−0.83
                         p=0.0096 反向（L644-645，五化合物 band-miss 组）；门
                         E_C491−max(E_decoy)=−1.40、CI [−0.87,+0.69] 跨 0（L646-647）。
  toc_graphic_p1        概念图（pocket→encoder→预算漏斗→四路线受阻）；
                         p 值同 fig_four_routes；ACS TOC 规格 3.25×1.75 in。

对标文献（PoseCheck / PoseBusters2025 / DiffSBDD / BeyondAffinity / NEAT-POCKET）
提炼的设计法则，本轮全部落实：
  R1 非对称面板网格：主导面板占 55–70% 宽（width_ratios），不用等分三分；
  R2 参考线在“线端直接标注”，不进图例（α*/watermark/哨兵/描述符线）；
  R3 每个被画量直接标值（6–6.5pt，bold 用于关键值）；
  R4 分布+摘要同绘：per-seed 点叠在 mean bar 上（fiveway）；
  R5 区间带 = 同色浅填充 + 深色端帽线（v3/labels divergence、CI band）；
  R6 全文配色语义恒定：blue=表示/预算、green=复现/健康、grey=null/参考/水印、
     orange=v2、coral=v3/失败证据、purple=labels 路线；
  R7 面板字母 bold 8pt 左上、刻度 7pt、故事注记 italic 6.5pt grey 置空白区；
  R8 面板间留白≥0.35 in，caption 逐面板 (a)(b)(c) 发现式叙述。

弃用：fig4_threegen_arc.png（2026-09-29 归档，Main Fig 2 的重复，不再引用，不重画）。
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import OI, DOUBLE_COL, SINGLE_COL, setup, save

setup()

FGFR2 = Path(__file__).resolve().parents[2] / "data"
G6 = FGFR2 / "g6"
EVAL = Path(__file__).resolve().parents[2] / "code" / "figures" / "data"

BLUE, CORAL, GREEN, ORANGE, GREY = (
    OI["blue"], OI["coral"], OI["green"], OI["orange"], OI["grey"])
SKY = OI["sky"]
PURPLE = OI["purple"]      # 第四路线（explicit labels）专用色（R6）
INK = "#303030"


def save1(fig, name):
    save(fig, name, sub="audit_figs")


def panel_label(ax, letter, x=-0.155, y=1.0):
    """R7：面板字母 bold 8pt，统一放坐标区左上（axes fraction）。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="left", va="bottom")


# ===================== Main Fig 1 — overview（概念图） =====================


# ===================== Main Fig 2 — three-generation arc =====================


# ===================== Main Fig 3 — MI hierarchy =====================


# ===================== Main Fig 4 — toy budget =====================


# ===================== Main Fig 5 — undecidability =====================


# ===================== SI Fig S1 — five-way selectivity =====================
def fig1_sextet_sel():
    # eval/selectivity_main_table.md 主表（终版 v1.0）逐值转录；
    # mean 形为官方口径；lira 哨兵取 max 形 −0.917（方向核对，不构成校准证据）
    models = ["Pocket2Mol", "MolCRAFT", "FLOWR", "DiffSBDD",
              "Ours\n(FGFR2-cond.)"]
    mean_m = [-0.139, 0.458, 0.544, 0.577, 0.647]
    mean_s = [0.200, 0.052, 0.007, 0.025, 0.031]
    max_m = [-1.099, -0.273, -0.193, -0.092, -0.233]
    max_s = [0.335, 0.032, 0.010, 0.024, 0.112]
    LIRA = -0.917

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 2.6))
    x = np.arange(len(models))
    w = 0.36
    ax.bar(x - w / 2, mean_m, w, yerr=mean_s, error_kw=dict(lw=0.8),
           color=BLUE, label="mean form (official)", capsize=2)
    ax.bar(x + w / 2, max_m, w, yerr=max_s, error_kw=dict(lw=0.8),
           color=GREEN, label="max form (sensitivity)", capsize=2)
    for xi, m, s in zip(x - w / 2, mean_m, mean_s):
        ax.text(xi, m + (s if m >= 0 else -s) + (0.05 if m >= 0 else -0.05),
                f"{m:.3f}", ha="center", va="bottom" if m >= 0 else "top",
                fontsize=6.2, color=INK, rotation=90)
    for xi, m, s in zip(x + w / 2, max_m, max_s):
        ax.text(xi, m - s - 0.05, f"{m:.3f}", ha="center", va="top",
                fontsize=6.2, color=INK, rotation=90)
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(LIRA, color=GREY, lw=0.9, ls=(0, (4, 3)))
    # 2026-10-28 排版修复：ref 标签原 va=center 被虚线穿过 → 移到线上方
    ax.text(4.42, -0.89, "lirafugratinib ref\n(max form; covalent)",
            fontsize=6.2, color=GREY, va="bottom", ha="left",
            linespacing=1.25)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7.5)
    ax.set_ylabel("Sel$_{scalar}$  ($z_{FGFR2}-z_{off}$)")
    # 2026-10-28 排版修复：下界 −1.62 会把竖排 “−1.099” 标签下端挤出轴外
    # 压进刻度名区 → 扩到 −1.95 容纳
    ax.set_ylim(-1.95, 0.95)
    ax.set_xlim(-0.55, 5.6)
    # 2026-10-28 排版修复：图例原在左上，竖排 “0.458” 标签上端穿进图例
    # 第二行 → 图例移右上（该区无正条/标签）
    ax.legend(loc="upper right")
    ax.text(0.985, 0.035, "lower = more FGFR2-tilted",
            transform=ax.transAxes, ha="right", fontsize=6.2, color=GREY,
            style="italic")
    save1(fig, "fig1_sextet_sel")


# ===================== SI Fig S2 — PoseBusters six-way =====================
def fig2_posebusters_sixway():
    # 五池：eval/g4_posebusters_baselines_summary.json；Top-30：results json
    base = json.loads((EVAL / "g4_posebusters_baselines_summary.json")
                      .read_text())
    top_raw = json.loads((EVAL / "g4_posebusters_results.json").read_text())
    top_rel = json.loads((EVAL / "g4_posebusters_results_relaxed.json")
                         .read_text())

    def pct(pool):
        r, x = base[pool]["raw"], base[pool]["relaxed"]
        return (100 * r["n_pass"] / r["n"], f"{r['n_pass']}/{r['n']}",
                100 * x["n_pass"] / x["n"], f"{x['n_pass']}/{x['n']}")

    pools = [("FLOWR", "flowr"), ("Pocket2Mol", "p2mol"),
             ("DiffSBDD", "diffsbdd"), ("MolCRAFT", "molcraft"),
             ("Ours\n(full pool)", "armC_pool")]
    raw, raw_n, rel, rel_n = [], [], [], []
    for _, key in pools:
        a, b, c, d = pct(key)
        raw.append(a); raw_n.append(b); rel.append(c); rel_n.append(d)
    pools.append(("Ours\nTop-30", None))
    raw.append(100 * top_raw["n_pass"] / top_raw["n"])
    raw_n.append(f"{top_raw['n_pass']}/{top_raw['n']}")
    rel.append(100 * top_rel["n_pass"] / top_rel["n"])
    rel_n.append(f"{top_rel['n_pass']}/{top_rel['n']}")

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 2.5))
    x = np.arange(len(pools))
    w = 0.36
    ax.bar(x - w / 2, raw, w, color=ORANGE, label="raw diffusion geometry")
    ax.bar(x + w / 2, rel, w, color=BLUE, label="MMFF-relaxed (as used)")
    for xi, v, lab in zip(x - w / 2, raw, raw_n):
        ax.text(xi, v + 1.5, f"{v:.1f}\n({lab})", ha="center", va="bottom",
                fontsize=6.0, color=INK, linespacing=1.15)
    for xi, v, lab in zip(x + w / 2, rel, rel_n):
        ax.text(xi, v + 1.5, f"{v:.1f}\n({lab})", ha="center", va="bottom",
                fontsize=6.0, color=INK, linespacing=1.15)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pools], fontsize=7.5)
    ax.set_ylabel("PoseBusters pass rate (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper left")
    ax.annotate("worse than full pool\n(selection bias)", (5, 78),
                xytext=(3.62, 104), fontsize=6.2, color=GREY,
                arrowprops=dict(arrowstyle="->", color=GREY, lw=0.7),
                ha="center", linespacing=1.25)
    save1(fig, "fig2_posebusters_sixway")


# ===================== SI Fig S3 — FEP validation boundary =====================
def fig3_fep_boundary():
    # eval/FEP_calib_report_2026-09-17.md §1 判决表 + §8.1（逐值转录）
    cats = ["pemigatinib\n(F2−F4)", "INCB\n(F2−F1)",
            "INCB hinge\n(post-hoc)", "AZD\n(F2−F1, expl.)"]
    exp = [-2.5, -2.2, -2.2, 1.6]
    meas = [-3.48, 1.48, -1.87, -4.23]
    err = [0.42, 0.22, None, 0.91]
    # 判定：pemi 达标(边际)=green；incb/azd 不通过=coral；hinge post-hoc=grey
    mcol = [GREEN, CORAL, GREY, CORAL]

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 2.6))
    x = np.arange(len(cats))
    for i in range(len(cats)):
        ax.plot([x[i], x[i]], [exp[i], meas[i]], color=GREY, lw=0.8,
                zorder=1)
    ax.plot(x, exp, "D", mfc="white", mec=GREY, ms=5.5, mew=1.0, zorder=3,
            label="expected $\\Delta\\Delta G$")
    for xi, m, e, c in zip(x, meas, err, mcol):
        if e is None:
            ax.plot([xi], [m], "o", ms=5.5, mfc="white", mec=c, mew=1.2,
                    zorder=4)
        else:
            ax.errorbar([xi], [m], yerr=[e], fmt="o", ms=5.5, color=c,
                        capsize=2.5, elinewidth=0.9, zorder=4)
    # 2026-10-28 排版修复：measured 图例句柄原用蓝色，与实际三色系列
    # （green=达标 / coral=不通过 / grey=post-hoc）不符 → 拆成三条各配色
    ax.plot([], [], "o", ms=5.5, color=GREEN,
            label="measured (pass)")
    ax.plot([], [], "o", ms=5.5, color=CORAL,
            label="measured (fail)")
    ax.plot([], [], "o", ms=5.5, mfc="white", mec=GREY, mew=1.2,
            label="measured (post-hoc)")
    ax.annotate("sign flip", (1, 1.48), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=6.5, color=CORAL,
                fontweight="bold")
    ax.annotate("−1.87\n(2H: −1.78)", (2, -1.87), textcoords="offset points",
                xytext=(14, -6), ha="left", fontsize=6.2, color=GREY,
                linespacing=1.25)
    ax.text(-0.42, 2.6, "global RMSE 2.69 > cap 1.5\n→ L2 FAIL "
            "(preregistered)", fontsize=6.8, color=CORAL, va="top",
            linespacing=1.3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylabel("$\\Delta\\Delta G$ (kcal/mol)")
    ax.set_ylim(-5.6, 3.0)
    ax.set_xlim(-0.55, 3.55)
    # 4 条图例句柄改两列，避开 pemi 误差棒与右下注记
    ax.legend(loc="lower left", ncol=2, fontsize=6.5,
              columnspacing=1.2, handlelength=1.6)
    ax.text(0.99, 0.02, "hinge row = post-hoc sensitivity; "
            "preregistered verdict unchanged", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.0, color=GREY, style="italic")
    save1(fig, "fig3_fep_boundary")


# ===================== Main Fig — four-route exclusion map =====================
# 2026-10-28 新增。出处：main.tex L31-36/L530-532（四路线 p）、L203（α*）、
# L217/L230/L241/L517（n）、L238-240（watermark/v3 区间/9k 尾峰）、
# L518-519（labels 通道 divergence）、L219-221（v1 未接通）。


# ===================== Main Fig — v2 shortcut cautionary case ================
# 出处：main.tex L224-231（L_neg 0.155@134k、acc 0.91、z⁻ 漂移、shortcut 定性）、
# L878（margin m = 1.0）、L230（p = 0.6446）。


# ===================== Main Fig — graded separability ladder ================
# 出处：main.tex L329-339（三级读数）、L336-337（描述符 0.627/0.556）、
# L334（threshold 0.65）、L343-347（Pocket2Mol 6/6、0.35–0.41 vs 0.17–0.27）、
# L419-421（TargetDiff I_L/H 0.64–0.81 / 0.22–0.35）。


# ===================== Main Fig — five-way selectivity profile ==============
# 出处：main.tex L566-573 + Table 2 L590-608（mean±std、per-seed、q 值）、
# L199-200（方向约定）、L856-857（lirafugratinib 哨兵 −0.917，max form）。


# ===================== Main Fig — covalent geometry does not rescue =========
# 出处：main.tex L637-647（150 对/900 docks/0 失败、96.7% vs 92–93%、
# band 1.7–2.1 Å、E = −0.83 p = 0.0096、门 −1.40 CI [−0.87,+0.69]）、
# L633-635（27.7-fold kinact / 3.3-fold KI）。


# ===================== TOC graphic — the manuscript ================================
# 规格：ACS TOC 3.25×1.75 in。图形自解释，文字 ≤6 短词（图形教训：
# 手工摆小字极易碰撞）。出处：p 值 main.tex L530-532；预算概念 L359-388。
# 2026-10-28 排版修复：(i) encoder 溢出方框、info budget 压漏斗、null 撞
# 黑墙、0.96/0.44 被墙/箭头划穿 → 全面重排文字走廊（加宽 encoder 盒、
# 文字全部让开墙与箭头落点）；(ii) figstyle.save 的 bbox="tight" 把
# 3.25×1.75 裁到 ~2.67×1.39 → 本图单独 save 且显式 bbox_inches=None，
# axes 铺满整个 figure，媒体框精确 = 3.25×1.75 in。
def toc_graphic_p1():
    fig = plt.figure(figsize=(3.25, 1.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0.45, 10.1)
    ax.set_ylim(0.8, 5.35)
    ax.axis("off")

    # 左：口袋（灰色圆簇）
    import matplotlib.patches as mpatches
    pocket = [(1.05, 2.85), (1.5, 3.5), (2.2, 3.65), (2.75, 3.15),
              (2.8, 2.4), (2.2, 2.0), (1.45, 2.2)]
    for (px, py) in pocket:
        ax.add_patch(mpatches.Circle((px, py), 0.26, fc="0.85", ec="0.30",
                                     lw=0.7, zorder=2))
    for (x1, y1), (x2, y2) in zip(pocket[:-1], pocket[1:]):
        ax.plot([x1, x2], [y1, y2], color="0.30", lw=0.8, zorder=1)
    ax.text(1.95, 1.25, "pocket", ha="center", fontsize=7, color="0.25")

    # 编码器盒（加宽，文字留双侧余量）
    ax.add_patch(mpatches.FancyBboxPatch(
        (3.35, 2.45), 1.30, 1.10,
        boxstyle="round,pad=0.02,rounding_size=0.06", fc="white",
        ec="0.30", lw=0.9, zorder=3))
    ax.text(4.0, 3.0, "encoder", ha="center", va="center", fontsize=6.0,
            color="0.15")
    ax.add_patch(FancyArrowPatch((2.98, 2.95), (3.30, 3.00),
                                 arrowstyle="-|>", mutation_scale=8,
                                 color="0.35", lw=0.9))

    # 预算漏斗：粗→细三段（蓝，透明度递减）
    alphas = [0.55, 0.40, 0.28]
    poly_pts = [
        [(4.95, 3.62), (5.55, 3.62), (5.48, 3.26), (5.02, 3.26)],
        [(5.02, 3.26), (5.48, 3.26), (5.42, 2.94), (5.08, 2.94)],
        [(5.08, 2.94), (5.42, 2.94), (5.38, 2.66), (5.12, 2.66)],
    ]
    for pts, a in zip(poly_pts, alphas):
        ax.add_patch(mpatches.Polygon(pts, closed=True, fc=BLUE, ec=BLUE,
                                      lw=0.5, alpha=a, zorder=2))
    ax.text(5.22, 2.20, "info budget", ha="center", va="top", fontsize=6.5,
            color=BLUE)
    ax.add_patch(FancyArrowPatch((4.72, 3.00), (4.90, 3.16),
                                 arrowstyle="-|>", mutation_scale=8,
                                 color="0.35", lw=0.9))

    # 右：墙 + 四路线箭头（全部受阻）
    wall_x = 8.85
    ax.plot([wall_x, wall_x], [1.55, 4.40], color="0.25", lw=2.6,
            solid_capstyle="butt", zorder=3)
    route_cols = [PURPLE, ORANGE, GREEN, CORAL]
    y_ends = [4.15, 3.62, 3.10, 2.58]
    for ye, c in zip(y_ends, route_cols):
        ax.add_patch(FancyArrowPatch((5.45, 2.92), (wall_x - 0.16, ye),
                                     arrowstyle="-|>", mutation_scale=9,
                                     color=c, lw=1.1,
                                     connectionstyle="arc3,rad=0.08",
                                     zorder=2))
        ax.plot([wall_x - 0.02], [ye], marker="x", ms=5.5, mew=1.4,
                color=c, zorder=4)
    # p 值文字放右上走廊（墙顶上方，右对齐不再越过墙/箭头落点）
    ax.text(9.88, 5.15, "$p$ = 0.55 / 0.64", ha="right", va="center",
            fontsize=6, color="0.25")
    ax.text(9.88, 4.75, "0.96 / 0.44", ha="right", va="center", fontsize=6,
            color="0.25")
    # 底部标语左移，让出黑墙与 X 标记的走廊
    ax.text(6.7, 1.35, "4 routes --- all null", ha="center",
            va="bottom", fontsize=7, color="0.15", fontweight="bold")

    outdir = Path("outputs"
                  "/figs")
    outdir.mkdir(parents=True, exist_ok=True)
    # bbox_inches=None 显式覆盖 figstyle 的 savefig.bbox="tight"，pad=0：
    # 媒体框保持 figsize=3.25×1.75，不被裁剪缩水也不加 pad
    fig.savefig(outdir / "toc_graphic_p1.pdf", bbox_inches=None,
                pad_inches=0)
    fig.savefig(outdir / "toc_graphic_p1.png", bbox_inches=None,
                pad_inches=0, dpi=300)
    plt.close(fig)
    print("saved", outdir / "toc_graphic_p1.pdf")


if __name__ == "__main__":
    # 2026-11-03 拆分：10 张主图移至 fig_p1_<名>.py 独立脚本（逐图重画轮），
    # 本文件只保留 SI 三图 + TOC graphic；勿在此重画主图以免覆盖新版。
    toc_graphic_p1()
    fig1_sextet_sel()
    fig2_posebusters_sixway()
    fig3_fep_boundary()
    print("fig_p1.py: TOC + 3 SI figures (main figs split out 2026-11-03)")
