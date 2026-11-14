# -*- coding: utf-8 -*-
"""FamDiff 模型架构图（audit_figs Fig 1 级核心图）。

内容（main.tex §"The FamDiff model and its variant lineage" L276-310）：
  左 输入区        口袋原子图 c+（灰点云）+ 家族标签胶囊（8-way）
  中 TargetDiff 骨干（vendored, uni_o2 unchanged，底座深紫主框）
                   EGNN 口袋编码 → conditioning channels → uni_o2 SE(3) 去噪
                   + 时间步嵌入小框
  四条注入路线（2026-11-02 配色规范改版：全部换成"条件注入=橙系"语义，
  底座=深紫，与 NEAT-POCKET Fig1 蓝本一致）：
    FD-add  #E3822C  橙       neg-pocket MLP → ⊕ 加性进条件通道
    FD-FiLM #C03D3E  红橙     FiLM (γ, β) → 调制中间特征
    FD-ctx  #845B53  棕橙     负口袋原子 [c+|c−] 拼接 → 消息传递层
    FD-label#D95F02  强调橙   零初始化家族嵌入 → ⊕ 加和进条件
                     （#D95F02 与主基准图 fig_famdiff_bench.py 的 FamDiff
                       强调色一致；四种橙系深浅区分变体，#F5C08A 桃橙保留给
                       条件通道注入槽位 ⊕ 底衬，紫色保留给底座）
  右 输出           去噪点云 → 成键 → 2D 分子（RDKit 实画 FD-label 样品，
                    data/b1/normal/pocket_000/mols.sdf 第一条）
  底部窄条          signal-pathway audit：家族条件→输出通路，✕ 处
                    "channel verified open (divergence 2.7–5.7× bypass level),
                     panel unmoved (p = 0.96)"（正文 four_routes v3 数字）

箭头语义（三档，图内不混淆）：
  数据流      灰色实线箭头（输入→EGNN→条件通道→uni_o2→输出链）
  条件注入流  变体橙实线箭头 lw 1.2 + 起点小圆点（四条变体路径）
  审计旁路    棕橙虚线 + ✕（底部窄条，非数据流，虚线即"非前向"语义）
右上三例语义图例（B1 蓝本同款）：底座(紫) / 条件注入(桃橙) / audit(虚线)。

风格锚：audit_figs/figs/fig1_overview.png + figstyle.py（NPG、Arial、
粗体面板字母、圆角半透明填充框、灰箭头 V 箭头）。
版式参照 NEAT-POCKET Fig1（整页扁平彩色圆角矩形模块框图、条件模块高亮）。
描边统一规则：容器框 lw 1.0–1.1 / 模块框 lw 0.8 / 芯片 lw 0.6，
描边色 = 语义角色（底座紫 / 注入橙 / IO 灰）。
字号规则（JCIM 双栏 6.75in 终印宽，1pt≈1pt 印刷）：模块标签 ≥6.1pt，
关键模块（变体名、EGNN、uni_o2、c+ 输入）7.0–7.2pt 粗体。
输出：audit_figs/figs/fig_famdiff_arch.{pdf,png}（6.75×3.2 in，矢量 PDF）。
"""
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import OI, setup, save  # noqa: E402

setup()

# ---- 语义色（顶刊配方 B 节：底座紫 / 条件注入橙系 / 旁路虚线）----
BASE = "#5B2C87"     # 底座 TargetDiff 骨干（NEAT-POCKET Fig1 base 深紫）
COND = "#F5C08A"     # 条件通道注入槽位 ⊕ 底衬（NEAT conditioning 桃橙）
C_ADD = "#E3822C"    # FD-add  (v1) 注入路径 橙
C_FILM = "#C03D3E"   # FD-FiLM (v2) 注入路径 红橙
C_CTX = "#845B53"    # FD-ctx  (v3) 注入路径 棕橙（同橙系深浅）
C_LABEL = "#D95F02"  # FD-label(B1) 强调橙 = 主基准图 FamDiff 强调色
GREY = OI["grey"]
IO = "#606060"       # 输入/输出模块框描边（中性灰，非底座非注入）
INK = "#303030"
MUT = "#6A6A6A"      # 说明文字灰

W, H = 6.75, 3.2     # 双栏通栏 in


def tint(hexcol, a):
    """十六进制色 → (r,g,b,alpha) 浅填充。"""
    h = hexcol.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


def box(ax, x, y, w, h, fc, ec, lw=0.9, ls="-", rs=0.06, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={rs}",
                                linewidth=lw, facecolor=fc, edgecolor=ec,
                                linestyle=ls, zorder=z))


def capsule(ax, x, y, w, h, fc, ec, lw=0.9, z=3):
    box(ax, x, y, w, h, fc, ec, lw=lw, rs=h / 2, z=z)


def arrow(ax, x0, y0, x1, y1, color=MUT, lw=0.9, ls="-", z=2, ms=7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, zorder=z, shrinkA=0, shrinkB=0))


def inject(ax, x0, y0, x1, y1, color, lw=1.2, ms=7):
    """条件注入流：变体橙实线箭头 + 起点小圆点（与灰色数据流区分）。"""
    arrow(ax, x0, y0, x1, y1, color=color, lw=lw, ms=ms)
    ax.plot([x0], [y0], marker="o", ms=2.4, color=color, lw=0, zorder=4)


def seg(ax, x0, y0, x1, y1, color, lw=1.0, ls=(0, (4, 2.5)), z=2):
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, zorder=z,
            solid_capstyle="butt")


def dots(ax, x0, x1, y0, y1, n, color, rng, smin=2.5, smax=7, alpha=0.85):
    xs = rng.uniform(x0, x1, n)
    ys = rng.uniform(y0, y1, n)
    ss = rng.uniform(smin, smax, n)
    ax.scatter(xs, ys, s=ss, c=color, alpha=alpha, lw=0, zorder=4)


def fig_famdiff_arch():
    rng = np.random.default_rng(11)
    fig = plt.figure(figsize=(W, H), dpi=600)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    contain = []   # (text_artist, 容器矩形) 文字不得溢出框的自检登记

    def label(x, y, s, rect=None, **kw):
        t = ax.text(x, y, s, **kw)
        if rect is not None:
            contain.append((t, rect))
        return t

    # ================= 左：输入区 =================
    box(ax, 0.12, 1.90, 1.60, 0.88, tint(GREY, 0.06), IO, lw=1.0)
    dots(ax, 0.24, 1.60, 2.28, 2.66, 26, GREY, rng)
    label(0.92, 2.13, "pocket graph context $c^{+}$", rect=(0.12, 1.90, 1.72, 2.78),
          ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK)
    ax.text(0.92, 1.99, "(FGFR2 holo pocket)", ha="center", va="center",
            fontsize=6.1, color=MUT, style="italic")
    arrow(ax, 1.72, 2.30, 2.16, 2.19)

    # ================= 中：TargetDiff 骨干（底座深紫主框）=================
    box(ax, 2.05, 1.42, 2.10, 1.28, tint(BASE, 0.05), BASE, lw=1.1, rs=0.07)
    ax.text(3.48, 2.615, "unmodified TargetDiff", ha="center", va="center",
            fontsize=6.1, color=BASE, style="italic")
    ax.text(3.48, 2.535, "backbone (unchanged)", ha="center", va="center",
            fontsize=6.1, color=BASE, style="italic")

    # EGNN 口袋编码
    box(ax, 2.17, 2.00, 0.72, 0.40, "white", BASE, lw=0.8, rs=0.05)
    label(2.53, 2.27, "EGNN", rect=(2.17, 2.00, 2.89, 2.40), ha="center",
          va="center", fontsize=7.2, fontweight="bold", color=INK)
    ax.text(2.53, 2.13, "pocket encoder", ha="center", va="center",
            fontsize=6.3, color=MUT)

    # 条件通道：EGNN → uni_o2（灰=数据流），两个 ⊕ 注入槽位（桃橙底衬
    # + 变体色描边；add / label 的加性注入点）
    arrow(ax, 2.89, 2.20, 3.50, 2.20, color=MUT)
    for cx, cvar in ((3.00, C_ADD), (3.34, C_LABEL)):
        box(ax, cx - 0.09, 2.12, 0.18, 0.16, tint(COND, 0.9), cvar, lw=0.6,
            rs=0.03, z=4)
        ax.text(cx, 2.205, r"$\oplus$", ha="center", va="center", fontsize=9.5,
                color=INK, zorder=5)

    # uni_o2 去噪网络（叠层矩形 = 重复层组，NEAT 式提示）
    box(ax, 3.535, 1.935, 0.58, 0.54, "none", BASE, lw=0.7, rs=0.05, z=2)
    box(ax, 3.50, 1.90, 0.58, 0.54, "white", BASE, lw=0.9, rs=0.05)
    label(3.79, 2.30, "uni\\_o2".replace("\\_", "_"), rect=(3.50, 1.90, 4.08, 2.44),
          ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)
    ax.text(3.79, 2.16, "SE(3)", ha="center", va="center", fontsize=6.3,
            color=MUT)
    ax.text(3.79, 2.03, "denoiser", ha="center", va="center", fontsize=6.3,
            color=MUT)

    # 时间步嵌入小框
    box(ax, 3.45, 1.56, 0.65, 0.24, "white", IO, lw=0.8, rs=0.05)
    ax.text(3.775, 1.68, "$t$ embedding", ha="center", va="center",
            fontsize=6.4, color=INK)
    arrow(ax, 3.775, 1.80, 3.775, 1.895, color=MUT, lw=0.8, ms=6)

    # ================= 四条注入路线 =================
    # --- 上：FD-add（橙）MLP → ⊕ 条件通道 ---
    box(ax, 2.20, 2.84, 1.02, 0.32, tint(C_ADD, 0.14), C_ADD, lw=0.8, rs=0.05)
    label(2.71, 3.065, "FamDiff-add (v1)", rect=(2.20, 2.84, 3.22, 3.16),
          ha="center", va="center", fontsize=7.2, fontweight="bold",
          color=C_ADD)
    ax.text(2.71, 2.935, "neg-pocket MLP bias", ha="center", va="center",
            fontsize=6.3, color=INK)
    inject(ax, 3.00, 2.83, 3.00, 2.285, C_ADD)

    # --- 上：FD-FiLM（红橙）(γ, β) → 调制中间特征 ---
    box(ax, 3.40, 2.84, 1.02, 0.32, tint(C_FILM, 0.12), C_FILM, lw=0.8,
        rs=0.05)
    label(3.91, 3.065, "FamDiff-FiLM (v2)", rect=(3.40, 2.84, 4.42, 3.16),
          ha="center", va="center", fontsize=7.2, fontweight="bold",
          color=C_FILM)
    ax.text(3.91, 2.935, r"FiLM ($\gamma,\beta$) modulation", ha="center",
            va="center", fontsize=6.3, color=INK)
    inject(ax, 3.95, 2.83, 3.95, 2.49, C_FILM)

    # --- 下：FD-ctx（棕橙）负口袋原子 [c+|c−] 拼接 → 消息传递层 ---
    box(ax, 0.55, 0.96, 1.40, 0.44, tint(C_CTX, 0.12), C_CTX, lw=0.8, rs=0.05)
    label(1.25, 1.325, "FamDiff-ctx (v3)", rect=(0.55, 0.96, 1.95, 1.40),
          ha="center", va="center", fontsize=7.2, fontweight="bold",
          color=C_CTX)
    box(ax, 0.68, 1.075, 0.56, 0.185, "white", GREY, lw=0.6, rs=0.03)
    dots(ax, 0.74, 1.18, 1.115, 1.215, 4, GREY, rng, smin=2, smax=4.5)
    box(ax, 1.30, 1.075, 0.56, 0.185, "white", C_CTX, lw=0.6, rs=0.03)
    dots(ax, 1.36, 1.58, 1.115, 1.215, 4, C_CTX, rng, smin=2, smax=4.5)
    ax.text(1.25, 1.015, "multi-pocket context $[\\,c^{+}\\,|\\,c^{-}\\,]$",
            ha="center", va="center", fontsize=6.1, color=MUT)
    # 折线上行进 EGNN（消息传递层入口）
    seg(ax, 1.25, 1.40, 1.25, 1.62, C_CTX, lw=1.2, ls="-")
    inject(ax, 1.25, 1.62, 2.51, 2.00, C_CTX)

    # --- 家族标签胶囊 → FD-label ---
    capsule(ax, 2.02, 1.08, 1.08, 0.22, "white", INK, lw=0.8)
    label(2.56, 1.19, "family label (8-way)", rect=(2.02, 1.08, 3.10, 1.30),
          ha="center", va="center", fontsize=6.3, color=INK)
    inject(ax, 3.10, 1.19, 3.18, 1.19, C_LABEL, lw=0.9, ms=5.5)

    # --- 下：FD-label（强调橙）零初始化家族嵌入 → ⊕ 条件 ---
    box(ax, 3.18, 0.98, 1.16, 0.36, tint(C_LABEL, 0.12), C_LABEL, lw=0.8,
        rs=0.05)
    label(3.76, 1.245, "FamDiff-label (B1)", rect=(3.18, 0.98, 4.34, 1.34),
          ha="center", va="center", fontsize=7.2, fontweight="bold",
          color=C_LABEL)
    ax.text(3.76, 1.135, "zero-init family", ha="center", va="center",
            fontsize=6.3, color=INK)
    ax.text(3.76, 1.035, "embedding", ha="center", va="center", fontsize=6.3,
            color=INK)
    inject(ax, 3.34, 1.34, 3.34, 2.115, C_LABEL)

    # ================= 右：输出 =================
    arrow(ax, 4.15, 2.17, 4.26, 2.17)
    box(ax, 4.27, 1.86, 0.85, 0.70, "white", IO, lw=0.8, rs=0.05)
    dots(ax, 4.37, 5.02, 2.12, 2.48, 8, "#4A4A4A", rng, smin=3, smax=8)
    dots(ax, 4.60, 4.95, 2.12, 2.48, 3, BASE, rng, smin=4, smax=7)
    dots(ax, 4.75, 5.05, 2.12, 2.48, 3, C_LABEL, rng, smin=4, smax=7)
    ax.text(4.695, 1.96, r"denoised atoms $\hat{x}_0$", ha="center",
            va="center", fontsize=6.4, color=INK)
    arrow(ax, 5.12, 2.21, 5.23, 2.21)
    box(ax, 5.24, 2.02, 0.62, 0.38, "white", IO, lw=0.8, rs=0.05)
    ax.text(5.55, 2.27, "build bonds", ha="center", va="center", fontsize=6.6,
            color=INK)
    ax.text(5.55, 2.14, "(post-hoc)", ha="center", va="center", fontsize=6.1,
            color=MUT, style="italic")
    arrow(ax, 5.86, 2.21, 5.96, 2.21)

    # ---- 2D 分子：RDKit 实画 FD-label 样品（mols.sdf 第一条）----
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Draw import rdMolDraw2D
    sdf = (Path(__file__).resolve().parents[2] /
           "data/b1/normal/pocket_000/mols.sdf")
    mol = next(m for m in Chem.SDMolSupplier(str(sdf)) if m is not None)
    # SDF 携带 3D 构象：直接投影会导致键线断裂/重叠 → 取最大片段并重算 2D 坐标
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    mol = Chem.Mol(mol)
    AllChem.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DCairo(720, 470)
    o = d.drawOptions()
    o.bondLineWidth = 3.4
    o.minFontSize = 26
    o.maxFontSize = 30
    o.padding = 0.03
    o.useBWAtomPalette() if False else None
    o.clearBackground = True
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    png = d.GetDrawingText()
    img = plt.imread(io.BytesIO(png))
    ax_mol = fig.add_axes([5.97 / W, 1.86 / H, 0.76 / W, 0.62 / H])
    ax_mol.imshow(img)
    ax_mol.axis("off")
    box(ax, 5.97, 1.86, 0.76, 0.62, "none", IO, lw=0.8, rs=0.05)
    label(6.35, 1.75, "FamDiff-label sample", rect=(5.90, 1.62, 6.75, 1.82),
          ha="center", va="center", fontsize=6.1, color=INK)
    ax.text(6.35, 1.66, "(pocket\\_000)".replace("\\_", "_"), ha="center",
            va="center", fontsize=6.1, color=MUT, style="italic")

    # ============ 右上：语义图例（B1 蓝本三例式）============
    box(ax, 4.50, 2.955, 0.13, 0.09, BASE, BASE, lw=0.4, rs=0.02, z=3)
    label(4.68, 3.00, "base model", rect=(4.45, 2.85, 6.75, 3.16), ha="left",
          va="center", fontsize=6.2, color=INK)
    box(ax, 5.20, 2.955, 0.13, 0.09, tint(COND, 1.0), COND, lw=0.4, rs=0.02,
        z=3)
    label(5.38, 3.00, "conditioning", rect=(4.45, 2.85, 6.75, 3.16), ha="left",
          va="center", fontsize=6.2, color=INK)
    seg(ax, 6.01, 3.00, 6.17, 3.00, C_CTX, lw=1.0)
    label(6.21, 3.00, "audit path", rect=(4.45, 2.85, 6.75, 3.16), ha="left",
          va="center", fontsize=6.2, color=INK)

    # ================= 底部窄条：signal-pathway audit =================
    box(ax, 0.10, 0.10, 6.55, 0.40, "#F4F4F4", "#9C9C9C", lw=0.9, rs=0.06,
        z=1)
    ax.text(0.22, 0.30, "signal-pathway audit", ha="left", va="center",
            fontsize=7.0, fontweight="bold", color="#4A4A4A", zorder=5)
    # 家族条件（FD-ctx 载体）→ 输出 的审计通路（虚线 = 非数据流旁路，
    # 棕橙 = FD-ctx 语义色）
    # 2026-11-02 配方改版：✕ 4.40→4.00、注记起点 4.55→4.10（字号 5.8→6.2pt
    # 后为保右缘不溢出条带边框 6.65 左移；2026-10-27 的 1.297 标题右缘结论
    # 仍成立，7.0pt 标题右缘 ≈1.24 < 1.40）
    ax.plot([1.40, 1.40, 3.95], [0.94, 0.30, 0.30], color=C_CTX, lw=1.0,
            ls=(0, (4, 2.5)), zorder=4, solid_capstyle="butt")
    ax.plot([4.00], [0.30], marker="x", ms=6.5, mew=1.6, color=C_CTX,
            zorder=5)
    label(4.10, 0.345,
          "channel verified open — divergence 2.7–5.7$\\times$ bypass level",
          rect=(0.10, 0.10, 6.65, 0.50), ha="left", va="center", fontsize=6.2,
          color=C_CTX, zorder=5)
    label(4.10, 0.245, "panel unmoved ($p$ = 0.96)",
          rect=(0.10, 0.10, 6.65, 0.50), ha="left", va="center", fontsize=6.2,
          color=C_CTX, zorder=5)

    # ================= 自查：文字两两重叠 + 越界 + 溢出容器 =================
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    texts = [t for t in ax.texts]
    boxes = [t.get_window_extent(ren) for t in texts]
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                bad.append((texts[i].get_text()[:28], texts[j].get_text()[:28]))
    ax_bb = ax.get_window_extent(ren)
    for t, b in zip(texts, boxes):
        if (b.x0 < ax_bb.x0 - 1 or b.x1 > ax_bb.x1 + 1 or
                b.y0 < ax_bb.y0 - 1 or b.y1 > ax_bb.y1 + 1):
            bad.append(("OUT-OF-CANVAS", t.get_text()[:28]))
    for t, (cx0, cy0, cx1, cy1) in contain:
        bb = t.get_window_extent(ren)
        (dx0, dy0), (dx1, dy1) = ax.transData.inverted().transform(
            [[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if dx0 < cx0 - 0.01 or dx1 > cx1 + 0.01 or dy0 < cy0 - 0.01 or dy1 > cy1 + 0.01:
            bad.append(("OUT-OF-BOX",
                        f"{t.get_text()[:24]} [{dx0:.2f},{dy0:.2f},"
                        f"{dx1:.2f},{dy1:.2f}] vs {rect_str((cx0, cy0, cx1, cy1))}"))
    print("text-overlap check:", "PASS" if not bad else bad)

    save(fig, "fig_famdiff_arch", sub="audit_figs", dpi=600)


def rect_str(r):
    return f"({r[0]:.2f},{r[1]:.2f},{r[2]:.2f},{r[3]:.2f})"


if __name__ == "__main__":
    fig_famdiff_arch()
