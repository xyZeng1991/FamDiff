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
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import setup, save

setup()

# §0.2 全局字号/线宽阶梯：fig5_toy_budget 按 140 mm 放置宽 = 5.51 in 绘制（落地值=绘制值）
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
    "xtick.minor.size": 1.6, "xtick.minor.width": 0.5,
})

FGFR2 = Path(__file__).resolve().parents[2] / "data"
G6 = FGFR2 / "g6"

# §0.3 / §9 语义色字典：grey = null/参考层（base readout），蓝 = 表示/预算侧，
# 绿 = 复现/健康，红 = NPG 强调（fixed c⁺）；记号形双通道编码（○ ■ ▲ ◆）
REF = "#404040"


def save1(fig, name):
    save(fig, name, sub="audit_figs")


def panel_label(ax, letter, x=-0.18, y=1.08):
    """面板字母：10.5 pt 加粗小写，坐标区左上（axes fraction），不带括号。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="left", va="bottom")



# ---- 从 fig_p1.py 拆出（2026-11-03，逐图重画轮）。数字出处见 fig_p1.py 文档串。----


def fig5_toy_budget():
    # G6/toy/toy_budget.json（synthetic；逐值直读，无重算）
    toy = json.loads((G6 / "toy" / "toy_budget.json").read_text())
    il = [r["budget"]["I_L"] for r in toy["rows"]]
    strat = [("base", "o", REF, "Z$^{-}$ readout (base)"),
             ("train_side", "s", "#3C5488", "train-side"),
             ("sample_side", "^", "#00A087", "sample-side"),
             ("fixed_cplus_via_zminus", "D", "#E64B35", "fixed $c^{+}$ via Z$^{-}$")]

    # C2 修复：I_L≈0 处三策略标记互压 → 仅首点做视觉避让错位
    # （train −0.012 / sample 0 / fixed +0.012），其余 x 不错位；数据文件值一律不动。
    dx0 = {"train_side": -0.012, "sample_side": 0.0,
           "fixed_cplus_via_zminus": 0.012}

    def xs(key):
        return [v + (dx0.get(key, 0.0) if i == 0 else 0.0)
                for i, v in enumerate(il)]

    fig, axes = plt.subplots(1, 2, figsize=(5.51, 2.7))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.88, bottom=0.30,
                        wspace=0.32)

    def draw(ax, val):
        for key, mk, col, lab in strat:
            # base = 参考层（grey=null）：开口灰圈略大、垫底（zorder 低于策略层），
            # 与策略层值恒等叠合处以"灰圈衬底"保持可辨；线 lw 1.2（C5）
            if key == "base":
                kw = dict(ms=4.6, mfc="white", mec=col, mew=1.1,
                          lw=1.2, zorder=2.2)
            else:
                kw = dict(ms=3.5, mec="white", mew=0.6,
                          lw=1.0, zorder=3.0)
            ax.plot(xs(key), [val(r["strategies"][key]) for r in toy["rows"]],
                    marker=mk, color=col, label=lab, **kw)
        ax.set_xlim(-0.05, 0.95)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        # C6：数据点位左密右疏 → 次刻度落在其余真实数据 x 位
        ax.set_xticks([round(v, 4) for v in il[1:]], minor=True)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        fmt = FuncFormatter(lambda v, _: f"{v:g}")
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_xlabel("Budget $I_L$ (bits)")
        ax.grid(axis="y", ls="--", lw=0.4, alpha=0.3, zorder=0)

    ax = axes[0]
    draw(ax, lambda s: abs(s["corr"]))
    ax.axhline(0.2, color=REF, ls=":", lw=0.8, zorder=1)
    ax.annotate("|corr| = 0.2", xy=(1.0, 0.2),
                xycoords=("axes fraction", "data"),
                xytext=(-2, 3), textcoords="offset points",
                ha="right", va="bottom", fontsize=6.5, color=REF)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("|corr(output, $Y$)|")
    panel_label(ax, "a")

    ax = axes[1]
    draw(ax, lambda s: s["perm_p"])
    ax.axhline(0.05, color=REF, ls="--", lw=0.8, zorder=1)
    ax.annotate(r"$\alpha$ = 0.05", xy=(1.0, 0.05),
                xycoords=("axes fraction", "data"),
                xytext=(-2, 3), textcoords="offset points",
                ha="right", va="bottom", fontsize=6.5, color=REF)
    ax.set_ylim(-0.04, 1.02)
    ax.set_ylabel("Permutation $p$")
    panel_label(ax, "b")

    # C4 修复：双面板图例合一，整图一份，底部居中（frameless）。
    # 显式取 ax0 句柄，避免 fig.legend 默认收集两面板重复句柄（8 条目/2 行）。
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02),
               ncol=4, frameon=False, fontsize=8.5, handlelength=1.4,
               handletextpad=0.5, columnspacing=1.2, borderpad=0.35)
    save1(fig, "fig5_toy_budget")


if __name__ == "__main__":
    fig5_toy_budget()
