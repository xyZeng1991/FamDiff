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
                         bypass level 0.0226 Å；v3 0.06–0.13 Å（2.7–5.7×）；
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
                         1464/1408）；α*=0.017 L203；bypass level 0.0226 L238；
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
  R2 参考线在“线端直接标注”，不进图例（α*/bypass level/哨兵/描述符线）；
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
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import setup, save

setup()
# 逐图重画轮（2026-11-03）字号阶梯：正文 9 / 刻度=轴标=图例 8.5 /
# 关键值灰标 6.5 / 面板字母 10.5（放置宽 165mm = 绘制宽 6.50in，落地值=绘制值）
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
})

FGFR2 = Path(__file__).resolve().parents[2] / "data"
G6 = FGFR2 / "g6"
EVAL = Path(__file__).resolve().parents[2] / "code" / "figures" / "data"

# 论文级语义色字典（§0.3 定稿；本图只用 FD 四路线色 + 灰参考 + ink。
# 旧 OI 路线色映射（PURPLE/ORANGE/GREEN/CORAL）本轮作废，图内不得新旧混用）
FD = {"add": "#E3822C", "film": "#C03D3E",
      "ctx": "#845B53", "label": "#D95F02"}   # v1 add / v2 FiLM / v3 ctx / labels
REF = "#404040"   # 参考线/水位线（细虚 0.8pt，zorder 低于数据）
INK = "#303030"


def save1(fig, name):
    save(fig, name, sub="audit_figs")


def panel_label(ax, letter, x=-0.18, y=1.08):
    """面板字母 10.5pt bold 小写，坐标区左上（axes fraction）。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="left", va="bottom")



# ---- 从 fig_p1.py 拆出（2026-11-03，逐图重画轮）。数字出处见 fig_p1.py 文档串。----


def fig_four_routes():
    routes = ["v1\nadditive bias", "v2\nFiLM + InfoNCE",
              "v3\ngraph context", "labels\nexplicit family"]
    # §0.3 路线色（全文恒定）：v1 add / v2 FiLM / v3 ctx / labels = FD 四色，
    # 记号形双通道保灰度（a 面板 o/s/D/^ 白描边；b 面板 v1 保留 × 表"未接通"）
    cols = [FD["add"], FD["film"], FD["ctx"], FD["label"]]
    p_vals = [0.5527, 0.6446, 0.9576, 0.4449]   # 冻结：Abstract L31-36 / L530-532
    n_vals = [1408, 1357, 1464, 1408]            # 冻结：L217/L230/L241/L517（撤至 caption）

    fig, axes = plt.subplots(2, 1, figsize=(6.50, 3.3), sharex=True)
    fig.subplots_adjust(left=0.143, right=0.985, top=0.955, bottom=0.155,
                        hspace=0.14)
    x = np.arange(4)

    # ---- (a) permutation p，log 轴 + α*/α 参考线线端标注（R2）----
    # 逐点 p/n 标签与趋势句已按 §1 撤出（数值见冻结 caption，数字未改动）
    ax = axes[0]
    ax.set_yscale("log")
    ax.set_ylim(0.008, 2.0)
    ax.set_yticks([0.01, 0.05, 0.1, 0.5, 1.0])
    ax.set_yticklabels(["0.01", "0.05", "0.1", "0.5", "1.0"], fontsize=8.5)
    ax.axhline(0.017, color=REF, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0.05, color=REF, lw=0.7, ls=":", zorder=1)
    # 两参考线标签统一放线右端、上下错开（6.5pt 灰）
    ax.text(4.42, 0.0158, r"$\alpha^{*}$ = 0.017", ha="right", va="top",
            fontsize=6.5, color=REF)
    ax.text(4.42, 0.053, r"$\alpha$ = 0.05", ha="right", va="bottom",
            fontsize=6.5, color=REF)
    for xi, p, c, mk in zip(x, p_vals, cols, ["o", "s", "D", "^"]):
        # v1 用空心环（色边白芯），与 fig2_three_generation 统一；其余实心白描边
        if mk == "o":
            ax.plot([xi], [p], marker=mk, ms=6, ls="none", mfc="white",
                    mec=c, mew=1.1, zorder=3)
        else:
            ax.plot([xi], [p], marker=mk, ms=6, ls="none", mfc=c, mec="white",
                    mew=0.7, zorder=3)
    ax.set_ylabel("Permutation $p$ (global)", fontsize=8.5)
    panel_label(ax, "a")

    # ---- (b) 信号是否到达输出：divergence 点/区间带（R5）----
    ax = axes[1]
    ax.set_yscale("log")
    ax.set_ylim(0.0007, 0.55)
    ax.set_yticks([0.001, 0.01, 0.1, 0.4])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "0.4"], fontsize=8.5)
    ax.axhline(0.0226, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    # 线右端单行标注（b 面板两处关键值灰标之一）
    ax.text(4.42, 0.0245, "bypass level 0.0226", ha="right", va="bottom",
            fontsize=6.5, color=REF, zorder=4)

    def band(ax_, xc, lo, hi, col, w=0.34):
        """R5：区间带 = 同色浅填充 + 深色端帽线。"""
        ax_.fill_between([xc - w / 2, xc + w / 2], lo, hi, color=col,
                         alpha=0.22, linewidth=0, zorder=2)
        ax_.plot([xc, xc], [lo, hi], color=col, lw=1.2, zorder=3)
        for yy in (lo, hi):
            ax_.plot([xc - w / 2, xc + w / 2], [yy, yy], color=col, lw=1.2,
                     zorder=3)

    # v3 ctx：0.06–0.13 带 + 带中 D 记号 + 9k 尾峰 0.157 开圈
    #（"2.7–5.7×" "9k peak 0.157" 撤至 caption，数字未改动）
    band(ax, 2, 0.06, 0.13, FD["ctx"])
    ax.plot([2], [(0.06 * 0.13) ** 0.5], marker="D", ms=4.5, mfc=FD["ctx"],
            mec="white", mew=0.6, ls="none", zorder=4)
    ax.plot([2], [0.157], marker="o", ms=4.5, mfc="white", mec=FD["ctx"],
            mew=1.0, ls="none", zorder=4)
    # 关键值灰标（两处之二）：带端上方，避让 9k 开圈
    ax.text(2.24, 0.134, "0.06–0.13", ha="left", va="bottom", fontsize=6.5,
            color=REF, zorder=4)
    # v2 FiLM：bypass level 点（方形与 a 面板同记号；值标删，线标签已含 0.0226）
    ax.plot([1], [0.0226], marker="s", ms=6, mfc=FD["film"], mec="white",
            mew=0.7, ls="none", zorder=4)
    # labels：0.002–0.0075 带 + 带中 ^ 记号（区间值撤至 caption）
    band(ax, 3, 0.002, 0.0075, FD["label"])
    ax.plot([3], [(0.002 * 0.0075) ** 0.5], marker="^", ms=4.5,
            mfc=FD["label"], mec="white", mew=0.6, ls="none", zorder=4)
    # v1 add：未接通（× 记号保留；"never reaches the backbone" 撤至 caption）
    ax.plot([0], [0.0011], marker="x", ms=6, mew=1.4, color=FD["add"],
            ls="none", zorder=4)

    ax.set_xlim(-0.55, 4.45)
    ax.set_xticks(x)
    ax.set_xticklabels(routes, fontsize=8.5)
    ax.set_ylabel("Context$\\,\\rightarrow\\,$output\ndivergence ($\\mathrm{\\AA}$)",
                  fontsize=8.5)
    panel_label(ax, "b")
    save1(fig, "fig_four_routes")


if __name__ == "__main__":
    fig_four_routes()
