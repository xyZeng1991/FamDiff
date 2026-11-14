# -*- coding: utf-8 -*-
"""Fig 5 因果判据与四路线 —— 四面板合并大图（fig_famdiff_criterion）。

把论文三张图合并为一张 2×2 大图（6.50×5.6 in，放置宽 165 mm = 绘制宽）：
  a  置换判据示意（新画简图）      ← fig1_overview panel a 的判据概念
                                    + 手稿判据与边界节 C1
                                    （normal set vs permuted set，同一 FGFR2 口袋锚
                                    + 负上下文家族标签 FGFR1↔FGFR3/4 → same
                                    Sel_norm panel? → 置换检验 p；
                                    n_perm=10,000、Bonferroni α*=0.017 逐字符转录）
  b  四路线置换 p（移植）          ← fig_p1_fig_four_routes.py 面板 a 原样移植
  c  旁路与发散（移植）            ← fig_p1_fig_four_routes.py 面板 b 原样移植
                                    （watermark→bypass level 术语清理已生效）
  d  FiLM 训练侧健康 vs 生成侧 null ← fig_p1_fig_v2_shortcut.py 两面板压缩
                                    （L_neg 双条 + |z⁻| 漂移曲线；p=0.6446 小注）

数据出处（数字一律原样转录，禁止重算统计量；来源三脚本冻结清单逐值搬运）：
  面板 a   n_perm=10,000；α*=0.017
           （rewrite/cn_bilingual/C_判据与边界四节.md C1：paired permutation test,
            n_perm=10,000; three faces; Bonferroni α*=0.017；FGFR1 口袋换
            FGFR3/FGFR4；Sel_norm = 四口袋选择性面板）
  面板 b   p=0.5527/0.6446/0.9576/0.4449（Abstract L31-36 / L530-532）；
           n=1408/1357/1464/1408（L217/L230/L241/L517，撤至 caption）；
           α*=0.017（L203）；α=0.05
  面板 c   bypass level 0.0226 Å（L238，watermark→bypass level 术语清理）；
           v3 divergence 0.06–0.13 Å（2.7–5.7×）+ 9k 尾峰 0.157 Å（7.0×）
           （L238-240）；labels divergence 0.002–0.0075 Å（12k 起，L518-519）；
           v1 未接通（L219-221，× 记号画于 0.0011 与源脚本一致）
  面板 d   L_neg 0.155@134k、负类准确率 0.91（L224-226）；
           z⁻ 漂移 −218@90k → −482@100k → −945@134k（L227-228，画线数据点
           218/482/945 原样保留）；margin m=1.0 参考线；p=0.6446（L230）

军规执行：字号阶梯 9/8.5/10.5（关键值灰标 6.5–7pt，硬底 6.5）；
面板字母 10.5pt bold 小写左上；色字典 FD 四色 + 紫底座 #5B2C87 + NPG 绿
（健康语义，同 v2_shortcut 源图）+ 灰参考 #404040；无逐点数值标签
（关键值灰标 ≤2/面板，其余进 caption）；术语用清理后版本
（bypass level 非 watermark、set 非 arm、fixed protocol 非 frozen）。

输出：audit_figs/（figstyle）
      fig_famdiff_criterion.{pdf,png}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker as mticker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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
plt.rcParams["savefig.pad_inches"] = 0.03


def _lighten(hx, f):
    """紫族序阶用：f=0 原色，f=1 白（逐图重画方案 §0.3）。"""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(hx)
    return tuple(c + (1 - c) * f for c in (r, g, b))


# 论文级语义色字典（§0.3 定稿）：FD 四路线色 + 紫底座 + 灰参考 + NPG 绿（健康）
FD = {"add": "#E3822C", "film": "#C03D3E",
      "ctx": "#845B53", "label": "#D95F02"}   # v1 add / v2 FiLM / v3 ctx / labels
PURPLE = "#5B2C87"                  # 底座/基准（面板 a 口袋锚与 Sel_norm 判据框）
PURPLE_F = _lighten(PURPLE, 0.86)   # 淡紫填充
GREEN = "#00A087"                   # NPG：健康语义（同 v2_shortcut 源图）
REF = "#404040"                     # 参考线/水位线（细虚 0.8pt，zorder 低于数据）
INK = "#303030"
GREY_F = "#F6F6F6"                  # 判据框淡灰底


def save1(fig, name):
    save(fig, name, sub="audit_figs")


def panel_label(ax, letter, x=-0.18, y=1.08):
    """面板字母 10.5pt bold 小写，坐标区左上（axes fraction）。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="left", va="bottom")


def fig_famdiff_criterion():
    routes = ["v1\nadditive\nbias", "v2\nFiLM +\nInfoNCE",
              "v3\ngraph\ncontext", "labels\nexplicit\nfamily"]
    cols = [FD["add"], FD["film"], FD["ctx"], FD["label"]]
    p_vals = [0.5527, 0.6446, 0.9576, 0.4449]   # 冻结：Abstract L31-36 / L530-532
    n_vals = [1408, 1357, 1464, 1408]           # 冻结：L217/L230/L241/L517（撤至 caption）

    fig = plt.figure(figsize=(6.50, 5.6))
    gs = fig.add_gridspec(2, 2, left=0.118, right=0.985, top=0.90,
                          bottom=0.145, hspace=0.46, wspace=0.24)

    # ================= 面板 a：置换判据示意（新画简图）=================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "a", x=0.005, y=0.925)

    def box(x, y, w, h, fc, ec, lw=0.9, ls="-", zorder=3, rs=0.025):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rs}",
            linewidth=lw, facecolor=fc, edgecolor=ec, zorder=zorder,
            linestyle=ls, transform=ax.transAxes))

    def arrow(x0, y0, x1, y1, color=INK, lw=0.9, ls="-", zorder=2, ms=6,
              double=False):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="<|-|>" if double else "-|>",
            mutation_scale=ms, color=color, lw=lw, linestyle=ls,
            zorder=zorder, shrinkA=0, shrinkB=0, transform=ax.transAxes))

    # 两行：normal set / permuted set（同一 FGFR2 口袋锚 c+ + 负上下文家族标签）
    row_y = {"normal": 0.695, "permuted": 0.345}
    for name, yy, fam in (("normal", row_y["normal"], "FGFR1"),
                          ("permuted", row_y["permuted"], "FGFR3/4")):
        # 口袋锚（紫底座，两行完全同一 = "same held-out test pockets"）
        box(0.015, yy - 0.075, 0.295, 0.15, PURPLE_F, PURPLE, lw=1.0)
        ax.text(0.162, yy + 0.030, "FGFR2 pocket", transform=ax.transAxes,
                ha="center", va="center", fontsize=7.0, fontweight="bold",
                color=PURPLE)
        ax.text(0.162, yy - 0.032, "$c^{+}$ (pinned)", transform=ax.transAxes,
                ha="center", va="center", fontsize=6.5, color=PURPLE)
        # 拼接号
        ax.text(0.335, yy, "+", transform=ax.transAxes, ha="center",
                va="center", fontsize=10, fontweight="bold", color=INK)
        # 负上下文家族标签胶囊（唯一被置换的变量）
        box(0.37, yy - 0.05, 0.185, 0.10, "white", INK, lw=0.8, rs=0.05)
        ax.text(0.462, yy, fam, transform=ax.transAxes, ha="center",
                va="center", fontsize=8, fontweight="bold", color=INK)
        # 行名（set 非 arm）
        ax.text(0.02, yy + 0.105, f"{name} set", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=8.5, fontweight="bold",
                color=INK)
    ax.text(0.462, 0.815, "neg.-context family", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.5, color=REF, style="italic")
    # 标签置换：两胶囊之间虚线双向箭头（FGFR1 ↔ FGFR3/4）
    arrow(0.462, 0.625, 0.462, 0.415, color=REF, lw=0.9, ls=(0, (3, 2)),
          double=True, ms=5.5)

    # 右侧判据问题框：same Sel_norm panel?（淡紫 = 底座读出）
    box(0.575, 0.42, 0.415, 0.19, PURPLE_F, PURPLE, lw=1.0)
    ax.text(0.7825, 0.548, "same Sel$_{norm}$ panel?", transform=ax.transAxes,
            ha="center", va="center", fontsize=7.4, fontweight="bold",
            color=PURPLE)
    ax.text(0.7825, 0.462, "(4 pockets, fixed protocol)",
            transform=ax.transAxes, ha="center", va="center", fontsize=6.5,
            color=INK)
    arrow(0.56, row_y["normal"], 0.582, 0.570)
    arrow(0.56, row_y["permuted"], 0.582, 0.450)

    # 置换检验框（数字冻结：n_perm=10,000；α*=0.017）
    box(0.03, 0.015, 0.47, 0.215, GREY_F, REF, lw=0.9)
    ax.text(0.265, 0.190, "permutation test", transform=ax.transAxes,
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color=INK)
    ax.text(0.265, 0.118, "$n_{\\mathrm{perm}}$ = 10,000",
            transform=ax.transAxes, ha="center", va="center", fontsize=8,
            color=INK)
    ax.text(0.265, 0.046, "$\\alpha^{*}$ = 0.017", transform=ax.transAxes,
            ha="center", va="center", fontsize=8, color=INK)
    arrow(0.79, 0.415, 0.49, 0.235)

    # ================= 面板 b：四路线置换 p（four_routes a 移植）========
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(4)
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
    ax.set_xlim(-0.55, 4.45)
    ax.set_xticks(x)
    ax.set_xticklabels(routes, fontsize=8.5)
    ax.set_ylabel("Permutation $p$ (global)", fontsize=8.5)
    panel_label(ax, "b")

    # ================= 面板 c：旁路与发散（four_routes b 移植）==========
    ax = fig.add_subplot(gs[1, 0])
    ax.set_yscale("log")
    ax.set_ylim(0.0007, 0.55)
    ax.set_yticks([0.001, 0.01, 0.1, 0.4])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "0.4"], fontsize=8.5)
    ax.axhline(0.0226, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    # 线右端单行标注（术语清理：bypass level 非 watermark）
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
    band(ax, 2, 0.06, 0.13, FD["ctx"])
    ax.plot([2], [(0.06 * 0.13) ** 0.5], marker="D", ms=4.5, mfc=FD["ctx"],
            mec="white", mew=0.6, ls="none", zorder=4)
    ax.plot([2], [0.157], marker="o", ms=4.5, mfc="white", mec=FD["ctx"],
            mew=1.0, ls="none", zorder=4)
    # 关键值灰标（两处之二）：带端上方，避让 9k 开圈
    ax.text(2.24, 0.134, "0.06–0.13", ha="left", va="bottom", fontsize=6.5,
            color=REF, zorder=4)
    # v2 FiLM：bypass level 点（方形与 b 面板同记号）
    ax.plot([1], [0.0226], marker="s", ms=6, mfc=FD["film"], mec="white",
            mew=0.7, ls="none", zorder=4)
    # labels：0.002–0.0075 带 + 带中 ^ 记号
    band(ax, 3, 0.002, 0.0075, FD["label"])
    ax.plot([3], [(0.002 * 0.0075) ** 0.5], marker="^", ms=4.5,
            mfc=FD["label"], mec="white", mew=0.6, ls="none", zorder=4)
    # v1 add：未接通（× 记号）
    ax.plot([0], [0.0011], marker="x", ms=6, mew=1.4, color=FD["add"],
            ls="none", zorder=4)

    ax.set_xlim(-0.55, 4.45)
    ax.set_xticks(x)
    ax.set_xticklabels(routes, fontsize=8.5)
    ax.set_ylabel("Context$\\,\\rightarrow\\,$output\ndivergence ($\\mathrm{\\AA}$)",
                  fontsize=8.5)
    panel_label(ax, "c")

    # ============ 面板 d：FiLM 训练侧健康 vs 生成侧 null（压缩）=========
    gd = gs[1, 1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.42)

    # d 左：两条形 + margin 参考线（线端标注）
    ax1 = fig.add_subplot(gd[0, 0])
    ax1.barh([1, 0], [0.155, 0.91], height=0.5, color=[FD["film"], GREEN],
             zorder=3)
    ax1.axvline(1.0, color=REF, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax1.text(0.97, 1.44, "margin $m$ = 1.0", ha="right", va="bottom",
             fontsize=6.5, color=REF)
    # 条端值（合法层，仅 2 处，7pt 各自系列色）
    ax1.text(0.155, 1.33, "0.155", ha="left", va="bottom",
             fontsize=7, color=FD["film"])
    ax1.text(0.91, 0.33, "0.91", ha="right", va="bottom",
             fontsize=7, color=GREEN)
    ax1.set_yticks([1, 0])
    ax1.set_yticklabels(["$L_{\\mathrm{neg}}$", "neg-class\naccuracy"])
    ax1.set_xlim(0, 1.35)
    ax1.set_xticks([0, 0.5, 1.0])
    ax1.set_ylim(-0.6, 1.72)
    ax1.set_xlabel("Training-side value")

    # d 右：z⁻ 无界漂移（|z⁻|，log 轴）
    ax2 = fig.add_subplot(gd[0, 1])
    steps = [90, 100, 134]                       # k iterations，L227-228
    z = [218, 482, 945]                          # |z⁻|（正文为负值）
    ax2.plot(steps, z, "o-", color=FD["film"], ms=5, lw=1.2, zorder=3,
             markeredgecolor="white", markeredgewidth=0.7)
    # 关键值灰标仅 1 处（末点；其余值由 caption 承载）
    ax2.annotate("$-$945 @134k", (134, 945), textcoords="offset points",
                 xytext=(-2, 7), ha="right", va="bottom", fontsize=6.5,
                 color=REF)
    ax2.set_yscale("log")
    ax2.set_ylim(120, 2400)
    ax2.set_yticks([100, 200, 500, 1000, 2000])
    ax2.set_yticklabels(["100", "200", "500", "1000", "2000"])
    ax2.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.grid(axis="y", ls="--", lw=0.4, alpha=0.3, zorder=0)
    ax2.set_xticks(steps)
    ax2.set_xticklabels(["90", "100", "134"])
    ax2.set_xlabel("Training steps ($\\times$10$^{3}$)")
    ax2.set_ylabel("$|z^{-}|$")

    # 面板字母 d：放在右下块（两个子轴）整体左上角
    # 旧写法用生成器变量 ax 取 pos_b，实际拿到的是面板 c 的坐标 → d 跑到左下角
    pos_d1 = ax1.get_position()
    pos_d2 = ax2.get_position()
    x_letter = pos_d1.x0 - 0.16 * (pos_d2.x1 - pos_d1.x0)
    y_letter = pos_d1.y1 + 0.10 * pos_d1.height
    fig.text(x_letter, y_letter, "d", fontsize=10.5, fontweight="bold",
             ha="left", va="bottom")

    # ============ 自查：面板 a 文字两两重叠 + 越界 ============
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    ax_a = fig.get_axes()[0]
    texts = ax_a.texts
    boxes = [t.get_window_extent(ren) for t in texts]
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                bad.append((texts[i].get_text()[:24], texts[j].get_text()[:24]))
    ax_bb = ax_a.get_window_extent(ren)
    for t, b in zip(texts, boxes):
        if (b.x0 < ax_bb.x0 - 1 or b.x1 > ax_bb.x1 + 1 or
                b.y0 < ax_bb.y0 - 1 or b.y1 > ax_bb.y1 + 1):
            bad.append(("OUT-OF-AXES", t.get_text()[:24]))
    print("panel-a text-overlap check:", "PASS" if not bad else bad)

    save1(fig, "fig_famdiff_criterion")


if __name__ == "__main__":
    fig_famdiff_criterion()
