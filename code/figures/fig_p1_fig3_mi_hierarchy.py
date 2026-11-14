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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import OI, DOUBLE_COL, SINGLE_COL, setup, save

setup()
# §0.2 字号阶梯（fig3 按 140mm 放置宽 = 5.51in 绘制，落地值 = 绘制值；
# figstyle.setup() 的 7–8pt 阶梯系 6.75in 绘制口径，此处按放置宽覆盖）
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
    "hatch.linewidth": 0.6,
})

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


def panel_label(ax, letter, x=-0.18, y=1.08):
    """面板字母 10.5pt bold 小写，axes-fraction 左上（§0.2）。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="left", va="bottom")


# ---- 从 fig_p1.py 拆出（2026-11-03，逐图重画轮）。数字出处见 fig_p1.py 文档串。----


def fig3_mi_hierarchy():
    # 化学类：全稿  表 （logistic 0.64±0.19 / MLP 0.81±0.13，3 种子）
    # 激酶类：直读 mi_fano_from_g5.json summary（logistic 0.3528 / mlp 0.2249）
    fano = json.loads((G6 / "probe_dump" / "mi_fano_from_g5.json").read_text())
    kin_log = fano["summary"]["T2pb/logistic"]["I_L_over_H_mean"]
    kin_mlp = fano["summary"]["T2pb/mlp"]["I_L_over_H_mean"]
    # subtype 判据
    summ = json.loads((G6 / "undecidability" / "undecidability_summary.json")
                      .read_text())
    fgfr4_n = summ["layer2_fgfr4_n"]          # 7
    fgfr4_test = json.loads(
        (G6 / "undecidability" / "cluster_degeneracy.json").read_text()
    )["mde_vs_available"]["fgfr4_n_test_observed"]     # 0
    mde_req = summ["layer3_mde_n_per_class_delta_0.25"]  # 58
    g_c = summ["layer2_G_c"]                  # 1

    # 语义色（§0.3：本图无 FamDiff 变体 → probe 双色用 NPG，底座数据紫，参考灰）
    C_LOG, C_MLP = "#3C5488", "#00A087"       # logistic / MLP probe
    C_BASE, C_SEC = "#5B2C87", "#8491B4"      # 底座计数 / 次要计数（clusters）
    REF = "#404040"                           # 参考线 / 关键值灰标

    # 按 140mm 放置宽（5.51in）绘制；a 面板主导（R1 非对称网格）
    fig, axes = plt.subplots(1, 2, figsize=(5.51, 2.8),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.088, right=0.988, top=0.88, bottom=0.24,
                        wspace=0.28)

    # ---- (a) I_L/H hierarchy：分组条，化学类带 ±SD，subtype 槽位无数据 ----
    ax = axes[0]
    levels = ["Chemical class\n(kinase / non)", "Kinase class\n(TK / ST)",
              "FGFR subtype"]
    log_vals = [0.64, kin_log, 0.0]
    mlp_vals = [0.81, kin_mlp, 0.0]
    log_err = [0.19, np.nan, np.nan]          # ±SD 仅化学类（数据源如此）
    mlp_err = [0.13, np.nan, np.nan]
    x = np.arange(3)
    w = 0.34
    ax.grid(axis="y", ls="--", lw=0.4, alpha=0.3, zorder=0)
    ax.bar(x - w / 2, log_vals, w, yerr=log_err,
           error_kw=dict(lw=0.8, capsize=2, ecolor=INK),
           color=C_LOG, edgecolor="none", label="logistic probe", zorder=3)
    ax.bar(x + w / 2, mlp_vals, w, yerr=mlp_err,
           error_kw=dict(lw=0.8, capsize=2, ecolor=INK),
           color=C_MLP, hatch="//", edgecolor="#FFFFFF", linewidth=0.0,
           label="MLP probe", zorder=3)
    for xi, v in zip(x + w / 2, mlp_vals):    # 双通道：色 + 白斜纹，灰描边收边
        if v > 0:
            ax.add_patch(Rectangle((xi - w / 2, 0.0), w, v, fill=False,
                                   edgecolor="#666666", lw=0.8, zorder=4))
    # subtype 槽位：灰色短横线 + 短注（caption 逐字用 "unmeasurable"，原短语保留）
    ax.hlines(0.5, 2 - 0.38, 2 + 0.38, color="#808080", lw=1.2, zorder=2)
    ax.text(2.0, 0.42, "unmeasurable\n(test support 0)", ha="center",
            va="top", fontsize=6.5, color=REF, linespacing=1.3)
    ax.set_xticks(x)
    ax.set_xticklabels(levels)
    ax.set_ylabel("$I_L\\,/\\,H(Y_k)$")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper right")
    panel_label(ax, "a")

    # ---- (b) subtype 支持数：可用量 vs 需求参考线（落差才是论点）----
    ax = axes[1]
    cats = ["FGFR4\navailable", "FGFR4\nin test", "seq.\nclusters"]
    vals = [fgfr4_n, fgfr4_test, g_c]         # 7 / 0 / 1
    ax.grid(axis="y", ls="--", lw=0.4, alpha=0.3, zorder=0)
    bars = ax.bar(cats, vals, width=0.6,
                  color=[C_BASE, C_BASE, C_SEC], edgecolor="none", zorder=3)
    for b, v in zip(bars, vals):              # 条顶值（0 高度条必须有）
        ax.text(b.get_x() + b.get_width() / 2, v + 1.4, str(v), ha="center",
                va="bottom", fontsize=7, color=INK)
    # 需求是阈值不是量：从条改为满幅水平参考线，线右端标注
    ax.axhline(mde_req, color=REF, ls=(0, (5, 3)), lw=0.9, zorder=2)
    ax.text(1.0, mde_req + 1.4,
            f"required n/class = {mde_req} ($\\Delta$BA 0.25)",
            ha="right", va="bottom", fontsize=6.5, color=REF,
            transform=blended_transform_factory(ax.transAxes, ax.transData))
    ax.set_ylabel("Count")
    ax.set_ylim(0, 66)
    ax.set_yticks([0, 20, 40, 60])
    panel_label(ax, "b")
    save1(fig, "fig3_mi_hierarchy")


if __name__ == "__main__":
    fig3_mi_hierarchy()
