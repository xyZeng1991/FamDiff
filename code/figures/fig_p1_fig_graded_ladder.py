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
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import setup, save

setup()

# 逐图重画轮（2026-11-03）：字号/线宽阶梯见 逐图重画方案_2026-11-03.md §0.2
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
})


def lighten(hx, f):
    """f=0 原色，f=1 白（§0.3）。"""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(hx)
    return tuple(c + (1 - c) * f for c in (r, g, b))


NPG_BLUE = "#3C5488"   # chemical class / logistic probe（NPG，§0.3）
NPG_TEAL = "#00A087"   # kinase class / MLP probe（NPG，§0.3）
REF = "#404040"        # 参考线 / 关键值灰标
SLOT = "#808080"       # 无数据槽位 / 描述符刻线


def save1(fig, name):
    save(fig, name, sub="audit_figs")


def panel_label(ax, letter, x=-0.18, y=1.08):
    """面板字母 10.5pt bold 小写，统一放坐标区左上（axes fraction）。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="left", va="bottom")


def band(ax, xc, lo, hi, col, w):
    """区间带 = 同色浅填充 + 深色端帽线（R5）。"""
    ax.fill_between([xc - w / 2, xc + w / 2], lo, hi, color=lighten(col, 0.72),
                    linewidth=0, zorder=2)
    ax.plot([xc, xc], [lo, hi], color=col, lw=2.0, zorder=3)
    for yy in (lo, hi):
        ax.plot([xc - w / 2, xc + w / 2], [yy, yy], color=col, lw=1.3,
                zorder=3)


# ---- 从 fig_p1.py 拆出（2026-11-03，逐图重画轮）。数字出处见 fig_p1.py 文档串。----
# 2026-11-03 重画（§3 规格）：a/b 两面板度量不同 → 视觉异形（a=forest 阶梯
# balanced accuracy，b=区间图 I_L/H(Y_k)）；撤 ±值/区间值/描述符值/问号占位
# 混排与图内解释句；每面板关键值灰标 ≤2；参考线只留 chance 0.50 与
# threshold 0.65 两条满幅，描述符 0.627/0.556 改逐级灰色刻线。


def fig_graded_ladder():
    fig, axes = plt.subplots(1, 2, figsize=(6.50, 2.9),
                             gridspec_kw=dict(width_ratios=[1.5, 1]))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.86, bottom=0.25,
                        wspace=0.20)

    # ---- (a) 三级阶梯（forest 式；度量 = probe balanced accuracy）----
    ax = axes[0]
    ax.set_xlim(-0.55, 2.65)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", ls="--", lw=0.4, alpha=0.3, zorder=0)

    # 参考线只留 2 条满幅（§3）：chance 0.50 点线 / threshold 0.65 短虚线，
    # 线右端 6.5pt 灰标；CI 下界 0.632/0.592 不画不标（caption 载）
    ax.axhline(0.50, color=REF, lw=0.8, ls=":", zorder=1)
    ax.text(2.62, 0.508, "chance 0.50", ha="right", va="bottom",
            fontsize=6.5, color=REF, zorder=5)
    ax.axhline(0.65, color=REF, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(2.62, 0.658, "threshold 0.65", ha="right", va="bottom",
            fontsize=6.5, color=REF, zorder=5)

    # 化学类：recall 0.95–1.00 区间带 + 带端上方关键值灰标（本面板 1/2）
    band(ax, 0, 0.95, 1.00, NPG_BLUE, 0.30)
    ax.text(0, 1.006, "0.95–1.00", ha="center", va="bottom", fontsize=7,
            color=REF, zorder=5)

    # 激酶类：logistic ○ / MLP □ 两 errorbar 点，值不标（caption 载
    # 0.840±0.032 / 0.763±0.069 与 CI 下界 0.632/0.592）
    # 列位修正（终审抓出）：激酶类两组读数原画在化学列 ±0.08，应在激酶列 0.92/1.08
    ax.errorbar([0.92], [0.840], yerr=[0.032], fmt="o", ms=4.5,
                color=NPG_BLUE, capsize=2.5, elinewidth=0.9, mfc=NPG_BLUE,
                mec="white", mew=0.7, zorder=4)
    ax.errorbar([1.08], [0.763], yerr=[0.069], fmt="s", ms=4.2,
                color=NPG_TEAL, capsize=2.5, elinewidth=0.9, mfc=NPG_TEAL,
                mec="white", mew=0.7, zorder=4)

    # 描述符对照 0.627/0.556：逐级灰色刻线（各配其 probe 下方，不标值，
    # caption 给数）
    for xc, y in [(-0.08, 0.627), (1.08, 0.556)]:
        ax.plot([xc - 0.03, xc + 0.03], [y, y], color=SLOT, lw=1.3,
                solid_capstyle="butt", zorder=3)

    # subtype：无数据槽位 = 灰色短横线（y=0.5，宽 0.3）+ 短注（替换 17pt 问号；
    # caption 载 "undecidable (test support 0)"）
    ax.plot([1.85, 2.15], [0.50, 0.50], color=SLOT, lw=2.2,
            solid_capstyle="butt", zorder=3)
    ax.text(2, 0.40, "no test support", ha="center", va="top", fontsize=6.5,
            color=REF, zorder=5)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["chemical class\n(kinase / non)",
                        "kinase class\n(TK / ST)", "FGFR\nsubtype"],
                       fontsize=8.5)
    ax.set_xlabel("Label granularity")
    ax.set_ylabel("Probe balanced accuracy")
    panel_label(ax, "a")

    # ---- (b) 跨架构复现（区间图；度量 = I_L/H(Y_k)，与 (a) 异形区分）----
    ax = axes[1]
    ax.set_xlim(-0.62, 1.85)
    ax.set_ylim(0, 1.08)

    # Pocket2Mol 两带（chemical 0.35–0.41 / kinase 0.17–0.27）+ 带端上方
    # 关键值灰标 ×2（7pt）；6/6 复现结论句撤至 caption
    band(ax, 0, 0.35, 0.41, NPG_BLUE, 0.34)
    band(ax, 1, 0.17, 0.27, NPG_TEAL, 0.34)
    ax.text(0, 0.415, "0.35–0.41", ha="center", va="bottom", fontsize=7,
            color=REF, zorder=5)
    ax.text(0.86, 0.275, "0.17–0.27", ha="right", va="bottom", fontsize=7,
            color=REF, zorder=5)   # 左移避让 x=1.22 的 TargetDiff 参照细线

    # TargetDiff 参照 0.64–0.81 / 0.22–0.35：同 x 位错开、浅色空心端帽细线
    # （lw 0.8，无填充，不标值；数值载 main.tex 层级表）
    for xc, lo, hi, col in [(0, 0.64, 0.81, NPG_BLUE), (1, 0.22, 0.35, NPG_TEAL)]:
        lc = lighten(col, 0.45)
        ax.plot([xc + 0.22, xc + 0.22], [lo, hi], color=lc, lw=0.8, zorder=2)
        for yy in (lo, hi):
            ax.plot([xc + 0.15, xc + 0.29], [yy, yy], color=lc, lw=0.8,
                    zorder=2)

    # 两系列图例（右上图内，frameless，单份）
    handles = [Line2D([0], [0], color=NPG_BLUE, lw=2.5),
               Line2D([0], [0], color=lighten(NPG_BLUE, 0.45), lw=0.8)]
    ax.legend(handles, ["Pocket2Mol (probe)", "TargetDiff (reference)"],
              loc="upper right", handlelength=1.8, labelspacing=0.35,
              borderaxespad=0.2)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["chemical class", "kinase class"], fontsize=8.5)
    ax.set_ylabel("I$_L$ / H(Y$_k$)")
    panel_label(ax, "b")
    save1(fig, "fig_graded_ladder")


if __name__ == "__main__":
    fig_graded_ladder()
