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
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import setup, save

setup()

# ---- 2026-11-03 逐图重画轮：全局规格 rcParams（逐图重画方案 §0.2）----
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
})


def _lighten(hx, f):
    """紫族序阶用：f=0 原色，f=1 白（逐图重画方案 §0.3）。"""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(hx)
    return tuple(c + (1 - c) * f for c in (r, g, b))


PURPLE = "#5B2C87"                  # 底座/基准（§0.3 色字典）
PURPLE_F = _lighten(PURPLE, 0.86)   # 淡紫填充
FD_ADD, FD_FILM, FD_CTX = "#E3822C", "#C03D3E", "#845B53"   # v1/v2/v3
KINASE_E = _lighten(PURPLE, 0.35)   # 紫族序阶·中
SUBTYPE_E = _lighten(PURPLE, 0.65)  # 紫族序阶·浅（另有虚线双通道）
REF = "#404040"                     # 判据框/DPI 框/灰注
INK = "#303030"
GREY_F = "#F6F6F6"                  # 判据框/DPI 框淡灰底

# §11.1 字号阶梯：盒主文字 8.5 / 次要 8 / 路线 tag 9.5 bold / 面板字母 10.5
# （另有 1 处 6.5pt 灰注 "resolvability ↓"，不低于 6.5 自检线）
FS_MAIN, FS_SUB, FS_TAG = 8.5, 8.0, 9.5


def save1(fig, name):
    save(fig, name, sub="audit_figs")


def panel_label(ax, letter, x=-0.055, y=1.00, fontsize=10.5):
    """面板字母 10.5pt bold 小写（§0.2）。概念图面板无 y 轴标、版心左缘仅
    0.045 in 留白，故取 x=-0.055、基线 y=1.00 贴各面板左上角外。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize,
            fontweight="bold", ha="left", va="bottom", color="black")


# ---- 从 fig_p1.py 拆出（2026-11-03，逐图重画轮）。数字出处见本文件文档串。----


def fig1_overview():
    def box(ax, x, y, w, h, fc, ec, lw=0.9, ls="-", zorder=3):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
            linewidth=lw, facecolor=fc, edgecolor=ec, zorder=zorder,
            linestyle=ls, transform=ax.transAxes))

    def arrow(ax, x0, y0, x1, y1, color=INK, lw=0.9, ls="-", zorder=2, ms=6,
              double=False):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="<|-|>" if double else "-|>",
            mutation_scale=ms, color=color, lw=lw, linestyle=ls,
            zorder=zorder, shrinkA=1, shrinkB=1, transform=ax.transAxes))

    fig = plt.figure(figsize=(6.50, 2.80))  # 放置宽 165 mm，按实宽绘制（§0.1）
    gs = fig.add_gridspec(1, 3, left=0.045, right=0.99, top=0.90, bottom=0.03,
                          wspace=0.12)

    # ---- panel a: causal criterion（判定因果图）----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "a")

    box(ax, 0.03, 0.79, 0.94, 0.17, PURPLE_F, PURPLE, lw=1.0)
    ax.text(0.50, 0.905, "Same pinned context $c^{+}$", ha="center",
            va="center", fontsize=FS_MAIN, fontweight="bold", color=PURPLE)
    ax.text(0.50, 0.838, "(FGFR2 pocket)", ha="center", va="center",
            fontsize=FS_SUB, color=INK)

    arrow(ax, 0.30, 0.776, 0.215, 0.684)
    arrow(ax, 0.70, 0.776, 0.7625, 0.684)

    box(ax, 0.01, 0.43, 0.40, 0.24, "white", INK)
    ax.text(0.21, 0.595, "Normal", ha="center", va="center",
            fontsize=FS_MAIN, color=INK)
    ax.text(0.21, 0.505, "ensemble $e^{-}$", ha="center", va="center",
            fontsize=FS_SUB, color=INK)
    box(ax, 0.525, 0.43, 0.47, 0.24, "white", INK)
    ax.text(0.76, 0.615, "Permuted", ha="center", va="center",
            fontsize=FS_MAIN, color=INK)
    ax.text(0.76, 0.545, "ensemble $e^{-}$", ha="center", va="center",
            fontsize=FS_SUB, color=INK)
    ax.text(0.76, 0.475, "(family swapped)", ha="center", va="center",
            fontsize=FS_SUB, color=INK)

    arrow(ax, 0.428, 0.55, 0.507, 0.55, color=REF, ls=(0, (3, 2)),
          double=True)

    arrow(ax, 0.215, 0.416, 0.35, 0.379)
    arrow(ax, 0.7625, 0.416, 0.65, 0.379)
    box(ax, 0.125, 0.24, 0.75, 0.105, PURPLE_F, PURPLE, lw=1.0)
    ax.text(0.50, 0.2925, "Sel$_{norm}$ panel (4 pockets)", ha="center",
            va="center", fontsize=FS_MAIN, fontweight="bold", color=PURPLE)

    arrow(ax, 0.50, 0.226, 0.50, 0.176)
    box(ax, 0.03, 0.02, 0.94, 0.14, GREY_F, REF, lw=0.9)
    ax.text(0.50, 0.105, "effective iff panel shifts", ha="center",
            va="center", fontsize=FS_SUB, color=INK)
    ax.text(0.50, 0.052, "beyond chance ($p < 0.05$)", ha="center",
            va="center", fontsize=FS_SUB, color=INK)

    # ---- panel b: three generations（三代架构 + 判定读数；FD 三色 §0.3）----
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "b")

    rows = [
        ("v1", "additive bias", ("never reaches backbone",),
         "p = 0.5527", FD_ADD),
        ("v2", "FiLM + InfoNCE",
         ("energy-head shortcut", "($z^{-}\\rightarrow-945$)"),
         "p = 0.6446", FD_FILM),
        ("v3", "graph context", ("reaches output, family-blind",),
         "p = 0.9576", FD_CTX),
    ]
    tops, rh = (0.855, 0.565, 0.275), 0.24
    for (tag, mech, causes, p, ec), t in zip(rows, tops):
        yb = t - rh
        box(ax, 0.045, yb, 0.91, rh, "white", ec, lw=1.1)
        ax.text(0.075, t - 0.072, tag, ha="left", va="center",
                fontsize=FS_TAG, fontweight="bold", color=ec)
        ax.text(0.175, t - 0.072, mech, ha="left", va="center",
                fontsize=FS_MAIN, color=INK)
        ax.text(0.925, t - 0.072, p, ha="right", va="center",
                fontsize=FS_SUB, color=REF)   # 0.965 越过框右缘 0.955 → 内收留白
        if len(causes) == 1:
            ax.text(0.075, t - 0.162, causes[0], ha="left", va="center",
                    fontsize=FS_SUB, color=INK)
        else:
            ax.text(0.075, t - 0.135, causes[0], ha="left", va="center",
                    fontsize=FS_SUB, color=INK)
            ax.text(0.075, t - 0.198, causes[1], ha="left", va="center",
                    fontsize=FS_SUB, color=INK)
    ax.text(0.52, 0.905, "architectural generations", ha="center",
            va="bottom", fontsize=FS_SUB, color=REF, style="italic")
    arrow(ax, 0.50, tops[0] - rh - 0.002, 0.50, tops[1] + 0.004)
    arrow(ax, 0.50, tops[1] - rh - 0.002, 0.50, tops[2] + 0.004)

    # ---- panel c: information budget staircase（信息预算阶梯，紫族序阶）----
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "c")

    # I_L/H（正文 ）：chem 0.64/0.81，kinase 0.22–0.35；subtype 不可测
    # (name, edge, ls, box_y, box_h, name_y, [(val_y, val_str), ...])
    tiers = [
        ("chemical class", PURPLE, "-", 0.29, 0.36, 0.575,
         [(0.465, "$0.64\\pm0.19$ log"), (0.375, "$0.81\\pm0.13$ MLP")]),
        ("kinase class", KINASE_E, "-", 0.71, 0.16, 0.830,
         [(0.758, "$0.22-0.35$")]),
        ("subtype", SUBTYPE_E, (0, (3, 2)), 0.905, 0.08, 0.955,
         [(0.898, "no test support (n = 0)")]),
    ]
    for name, ec, ls, yb, h, ny, vals in tiers:
        box(ax, 0.05, yb, 0.15, h, "white", ec, lw=1.2, ls=ls)
        ax.text(0.24, ny, name, ha="left", va="center", fontsize=FS_MAIN,
                fontweight="bold", color=PURPLE)
        for vy, vs in vals:
            ax.text(0.24, vy, vs, ha="left", va="center", fontsize=FS_SUB,
                    color=INK)
    ax.text(0.30, 0.24, "resolvability \u2193", ha="center", va="center",
            fontsize=6.5, color=REF)

    box(ax, 0.05, 0.02, 0.94, 0.165, GREY_F, REF, lw=0.9)
    ax.text(0.50, 0.122, "DPI bound", ha="center", va="center",
            fontsize=FS_MAIN, fontweight="bold", color=INK)
    ax.text(0.50, 0.062,
            "$I(Y;\\,Y_k\\,|\\,c^{+})\\ \\leq\\ I(Z^{-};\\,Y_k\\,|\\,c^{+})$",
            ha="center", va="center", fontsize=FS_SUB, color=INK)

    save1(fig, "fig1_overview")


if __name__ == "__main__":
    fig1_overview()
