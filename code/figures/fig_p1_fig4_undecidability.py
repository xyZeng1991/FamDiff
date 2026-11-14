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

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import setup, save

setup()
# ---- 逐图重画轮（2026-11-03，方案 §0/§8）----
# 1) 本图按放置宽绘制：main.tex 以 0.85\textwidth（= 5.525 in ≈ 140 mm）放置，
#    故 figsize 宽 = 5.51 in（draw_scale = 1，落地字号 = 绘制字号）。
#    旧版按 6.75 in 绘制、放置缩至 0.85× → 6.2 pt 注记落地 ≈5.2 pt，跌破硬底。
# 2) 字号阶梯（§0.2）：刻度 = 轴标 = 8.5 pt；面板字母 10.5 pt bold；关键值灰标 6.5 pt。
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

# 论文级语义色字典（方案 §0.3，全论文恒定）：
PURPLE = "#5B2C87"   # 底座/基准参考（本图主角是"判据下限"这一基准量）
REF = "#404040"      # 参考线/水位线 + 关键值灰标

FIG_W = 5.51   # in，放置宽 140 mm，按此宽绘制
FIG_H = 2.8    # in


def save1(fig, name):
    save(fig, name, sub="audit_figs")


def panel_label(ax, letter, x=-0.18, y=1.08):
    """面板字母 10.5 pt 加粗小写，坐标区左上（axes fraction），不带括号。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="left", va="bottom")


# ---- 从 fig_p1.py 拆出（2026-11-03，逐图重画轮）。数字出处见 fig_p1.py 文档串。----


def fig4_undecidability():
    # G6/undecidability/ 原始 CSV/JSON（t2_undecidable.py 输出，直读）
    cp = {int(r["n"]): (float(r["best_case_lo"]), float(r["best_case_hi"]))
          for r in csv.DictReader(
              open(G6 / "undecidability" / "cp_best_case_widths.csv"))}
    mde = [(float(r["delta"]), int(r["n_per_class"])) for r in csv.DictReader(
        open(G6 / "undecidability" / "mde_curves.csv"))]
    summ = json.loads((G6 / "undecidability" / "undecidability_summary.json")
                      .read_text())
    n_avail = summ["layer2_fgfr4_n"]          # 7
    # ΔBA = 0.25 档的 required n/class（= 58）从 mde 曲线直读，不另手抄
    d25, n25 = next(m for m in mde if abs(m[0] - 0.25) < 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    # 左缘 = a 轴标（两行，旋转 90°，横向仅占行高）+ 刻度列 ≈ 0.55 in；
    # 面板间 = b 轴标 + b 刻度 + 呼吸 ≈ 0.71 in；两面板各 ≈ 2.13 in。
    fig.subplots_adjust(left=0.0999, right=0.9909, top=0.885, bottom=0.135,
                        wspace=0.331)

    # (a) best-case CP CI (k=n)：六条区间线统一底座紫；n=7 同色加重（lw+端帽）
    ax = axes[0]
    ns = [7, 10, 20, 50, 100, 200]
    for n in ns:
        lo, hi = cp[n]
        emph = (n == 7)
        ax.plot([n, n], [lo, hi], color=PURPLE,
                lw=1.8 if emph else 1.0, zorder=3)
        cap_kw = dict(marker="_", color=PURPLE, zorder=3, ls="none",
                      ms=10 if emph else 7, mew=2.0 if emph else 1.1)
        ax.plot([n, n], [lo, lo], **cap_kw)
        ax.plot([n, n], [hi, hi], **cap_kw)
    # 参考线（§5：chance / strong，线端直接标注）
    ax.axhline(0.5, color=REF, ls=":", lw=0.8, zorder=1)
    ax.axhline(0.75, color=REF, ls=(0, (4, 2)), lw=0.8, zorder=1)
    ax.text(408, 0.512, "chance", fontsize=6.5, color=REF,
            ha="right", va="bottom", zorder=2)
    ax.text(408, 0.758, "strong", fontsize=6.5, color=REF,
            ha="right", va="bottom", zorder=2)
    # n=7 档唯一关键值灰标（§8：箭头式注记撤除，缩为 1 处；数值冻结 0.41）
    ax.text(6.2, 0.55, "width 0.41", fontsize=6.5, color=REF,
            ha="left", va="center", zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(5.4, 420)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Class support $n$")
    ax.set_ylabel("Balanced-accuracy 95% CI\n(best case, $k$ = $n$)")
    panel_label(ax, "a")

    # (b) MDE 曲线 vs 可用量：曲线/强调点统一底座紫；log y 补规整显式刻度
    ax = axes[1]
    d = [m[0] for m in mde]
    nreq = [m[1] for m in mde]
    ax.plot(d, nreq, "s-", color=PURPLE, ms=3.5, lw=1.0, zorder=3)
    ax.axhline(n_avail, color=REF, ls="--", lw=0.8, zorder=1)
    # FGFR4 可用线端单行标（"(test = 0)" 撤至正文，main.tex L939-940 已述）
    ax.text(0.09, 7.6, f"available = {n_avail}", fontsize=6.5, color=REF,
            ha="left", va="bottom", zorder=2)
    # ΔBA 0.25 档强调点 + 唯一白底框关键值灰标（§8 规格）
    ax.plot([d25], [n25], "o", ms=6, color=PURPLE, zorder=4)
    ax.annotate(f"{n25} per class", (d25, n25),
                textcoords="offset points", xytext=(6, 10), ha="left",
                fontsize=6.5, color=REF, zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                          alpha=0.85))
    ax.set_yscale("log")
    ax.set_ylim(5, 900)
    ax.set_yticks([10, 20, 50, 100, 300])
    ax.set_yticklabels(["10", "20", "50", "100", "300"])
    ax.set_xlim(0.08, 0.52)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Meaningful $\\Delta$ balanced accuracy")
    ax.set_ylabel("Required $n$ per class\n($\\alpha$ = 0.05, power 0.8)")
    panel_label(ax, "b")
    save1(fig, "fig4_undecidability")


if __name__ == "__main__":
    fig4_undecidability()
