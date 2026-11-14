# -*- coding: utf-8 -*-
"""FamDiff 定性案例展示图（模型论文标配）。

布局（照抄 NEAT-POCKET Fig4 网格 + DecompDiff Fig5 行对比 + TargetDiff S5 经验）：
  行 = 模型臂（FD-label / FD-ctx / FD-add；底座基线无本地 SDF 不画）
  列 = 同一口袋三档取样：best / median / worst
  取样规则（写进 caption，防 cherry-pick 质疑）：各臂对该口袋生成的全部分子按
  FGFR2 Vina minimized score 升序排序（越负越好），best = 第 1 名，
  median = 中位排名（n 偶数时取下中位，即第 (n+1)/2 名），worst = 最后一名；
  仅纳入对接成功且有本地结构的分子（n = 各臂实际参与排名的数量，见行标）。
  每格 = RDKit 2D 骨架 + 角标（Vina 分、QED、配体 id 便于复核）。

口袋选择（先算覆盖再定）：FD-add 臂的 FGFR2 对接只覆盖 pocket_000–010；
  其中 pocket_000 的 FD-label mols.sdf 截断（49 条对接记录只剩 7 条完整结构），
  故取代表性第二好且三臂结构完整的 pocket_001
  （各臂中位 -7.93 / -7.16 / -7.65 vs 全局 -8.16 / -7.39 / -7.55，偏差最小）。

分子渲染：Draw.MolToImage 单分子 PNG（避开 MolsToGridImage 的 Boost 参数坑），
  matplotlib imshow + 矢量文字角标（PDF 文字不栅格化）。

2026-11-03 重画（逐图方案 §10 + 通用工艺简报）：
  1) 行标撤 90° 旋转，改水平两行式 "FD-label
(n = 48)"（8.5pt bold 行色，
     左对齐垂直居中）；行序不变。
  2) 行色换论文 FD 色字典：FD-label #D95F02 / FD-ctx #845B53 / FD-add #E3822C，
     行标、格内分隔线、Vina 数值三处同步换色。
  3) 分子按固定 Å→像素比例尺统一渲染（mol_png 重写为 MolDraw2DCairo：
     U=100 px/Å + pad 30px、画布宽 ≥600px；imshow extent 按各分子坐标跨度
     等比映射，九格共享同一 in/Å 比例尺，上限 0.92 格宽 / 0.64 格高），
     取代旧版逐格独立 fit 画布。
  4) 顶部标题/副题与底部两行取样规则脚注撤除（caption 已含取样规则、
     n=48/47/44 与 "ligand identifiers in gray"）；列头 Best/Median/Worst 保留。
  5) 角标规格统一：Vina（行色 8.5pt bold）/ QED（#404040 8pt）居中两行，
     配体 id 左上 6.5pt 灰。
  6) 首列宽 0.16 规格在 8.5pt bold 水平 "FD-label" 下物理放不下
     （需 ≈0.47 in，0.16 比例只给 ≈0.29 in），取 0.30 为最小可容纳值；
     figsize 按放置宽 152mm = 5.98 in 绘制，其余留白参数沿用。
"""
import sys, csv
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.QED import qed
RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import setup, save, DATA

setup()

POCKET = "pocket_001"
PID = "p001"
ARMS = [  # (行标, 数据根目录, 行头色)——论文 FD 色字典（逐图方案 §0.3/§10）
    ("FD-label", DATA / "b1",                                   "#D95F02"),
    ("FD-ctx",   DATA / "gen_archive" / "sanity_gen_v3",        "#845B53"),
    ("FD-add",   DATA / "gen_archive" / "sanity_gen",           "#E3822C"),
]
TIERS = ["best", "median", "worst"]
TIER_LABEL = {"best": "Best", "median": "Median", "worst": "Worst"}
MINUS = "\u2212"

# 统一比例尺渲染参数（逐图方案 §10.4）
PX_PER_ANGSTROM = 100   # U：每 Å 像素数（画布宽不足 600px 时按分子抬升）
CANVAS_PAD_PX = 30      # 画布四周留白（px）
CANVAS_MIN_W_PX = 600   # 格宽 ≈44mm → ≥345 dpi，满足栅格 ≥300dpi


def load_dock_fgfr2(armdir, pid):
    """该臂 normal 口袋生成分子对 FGFR2 的 Vina minimized score，{m 索引: 分}。"""
    f = armdir / "dock" / "normal_FGFR2.csv"
    if not f.exists():
        f = armdir / "dock" / "normal_all.csv"   # v2/v3 归档：多受体合并表
    out = {}
    with open(f) as fh:
        for row in csv.DictReader(fh):
            if row["receptor"] != "FGFR2":
                continue
            p, m = row["ligand"].split("_")
            if p != pid:
                continue
            try:
                out[int(m[1:])] = float(row["minimize"])   # m012 -> 12
            except (TypeError, ValueError):
                continue   # 对接失败（err:...）不计入排名
    return out


def tier_rank(n, tier):
    """排序后取位：best=第 1，median=下中位，worst=第 n。"""
    return {"best": 0, "median": (n - 1) // 2, "worst": n - 1}[tier]


def pick_cells(armdir):
    """返回 {tier: (ligand_id, vina, qed, mol2d)} 与 n（参与排名数）。"""
    sdf = armdir / "normal" / POCKET / "mols.sdf"
    mols = [m for m in Chem.SDMolSupplier(str(sdf), removeHs=False)]
    scores = load_dock_fgfr2(armdir, PID)
    ranked = sorted(((i, s) for i, s in scores.items()
                     if i < len(mols) and mols[i] is not None),
                    key=lambda kv: kv[1])
    n = len(ranked)
    cells = {}
    for tier in TIERS:
        idx, vina = ranked[tier_rank(n, tier)]
        mol = Chem.RemoveHs(mols[idx])
        q = qed(mol)
        rdDepictor.Compute2DCoords(mol)
        cells[tier] = (f"{PID}_m{idx:03d}", vina, q, mol)
    return cells, n


def coord_spans(mol):
    """2D 描述坐标跨度（Å）——统一比例尺的基准（不含原子标签外溢，误差 ≲2%）。"""
    pos = mol.GetConformer().GetPositions()
    return (pos[:, 0].max() - pos[:, 0].min(),
            pos[:, 1].max() - pos[:, 1].min())


def mol_png(mol, span):
    """固定 Å→像素比例尺渲染单分子 PNG（逐图方案 §10.4）。

    画布 (span×U + 2×pad) 与坐标跨度成比例 ⇒ RDKit 内部 fit 出的每 Å 像素数
    在九格间一致；配合 imshow 端按 span 等比定 extent，九格共享同一 in/Å。
    """
    sx, sy = span
    u = max(PX_PER_ANGSTROM, (CANVAS_MIN_W_PX - 2 * CANVAS_PAD_PX) / sx)
    w = int(sx * u) + 2 * CANVAS_PAD_PX
    h = int(sy * u) + 2 * CANVAS_PAD_PX
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    img = Image.open(BytesIO(drawer.GetDrawingText()))
    img.load()
    return img


# ---------------------------------------------------------------- 布局
FIG_W, FIG_H = 5.98, 5.25          # 放置宽 152mm，按放置宽绘制（落地值=绘制值）
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=600)
gs = GridSpec(4, 4, figure=fig,
              width_ratios=[0.30, 1, 1, 1],   # 0.16 放不下水平 8.5pt bold 行标
              height_ratios=[0.055, 1, 1, 1],
              left=0.008, right=0.995, top=0.952, bottom=0.062,
              wspace=0.05, hspace=0.14)

# 列头（居中于三列；标题/副题已撤归 caption）
for j, tier in enumerate(TIERS):
    ax = fig.add_subplot(gs[0, j + 1]); ax.axis("off")
    ax.text(0.5, 0.0, TIER_LABEL[tier], ha="center", va="bottom",
            fontsize=9, fontweight="bold")

info = {}
cell_axes = {}
cell_meta = {}   # (i, j) -> dict(lig, vina, q, mol, span, img, extent, id_t)
for i, (label, armdir, color) in enumerate(ARMS):
    cells, n = pick_cells(armdir)
    info[label] = (cells, n)
    # 行头（水平两行式，含参与排名的 n；不旋转）
    axl = fig.add_subplot(gs[i + 1, 0]); axl.axis("off")
    axl.text(0.0, 0.5, f"{label}\n(n = {n})", ha="left", va="center",
             fontsize=8.5, fontweight="bold", color=color, linespacing=1.3)
    for j, tier in enumerate(TIERS):
        lig, vina, q, mol = cells[tier]
        ax = fig.add_subplot(gs[i + 1, j + 1]); ax.axis("off")
        cell_axes[(i, j)] = ax
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        # 白底格 + 细边框（格子间距由 GridSpec wspace/hspace 提供）
        ax.add_patch(Rectangle((0, 0), 1, 1, fc="white", ec="0.82", lw=0.7,
                               transform=ax.transAxes, zorder=0))
        # 行色细分隔线（把行头色带进格子），上为分子带、下为 Vina/QED 角标带
        ax.plot([0.06, 0.94], [0.215, 0.215], color=color, lw=0.9,
                alpha=0.85, zorder=2)
        # 角标：Vina（行色，加粗）· QED（灰）——居中两行
        ax.text(0.5, 0.138, f"Vina {MINUS}{abs(vina):.1f}", ha="center",
                va="center", fontsize=8.5, fontweight="bold", color=color,
                zorder=3)
        ax.text(0.5, 0.045, f"QED {q:.2f}", ha="center", va="center",
                fontsize=8, color="#404040", zorder=3)
        # 顶部配体 id（可复核，防 cherry-pick；caption 已声明 gray）
        id_t = ax.text(0.04, 0.995, lig, ha="left", va="top", fontsize=6.5,
                       color="0.45", zorder=3)
        cell_meta[(i, j)] = dict(lig=lig, vina=vina, q=q, mol=mol,
                                 span=coord_spans(mol), img=None,
                                 extent=None, id_t=id_t, color=color)

# ------------------------------------------------- 分子统一比例尺（两遍铺图）
MOL_BAND = (0.255, 0.895)          # 分子带：顶带配体 id、底带 Vina/QED
MAX_W_FRAC, MAX_H_FRAC = 0.92, 0.64
fig.canvas.draw()                  # 先出 renderer 才能量格子物理尺寸
ren = fig.canvas.get_renderer()
bb0 = cell_axes[(0, 0)].get_window_extent(ren)
cell_w_in = bb0.width / fig.dpi
cell_h_in = bb0.height / fig.dpi
scale = min(min(MAX_W_FRAC * cell_w_in / m["span"][0],
                MAX_H_FRAC * cell_h_in / m["span"][1])
            for m in cell_meta.values())          # in/Å，九格共享
cy = sum(MOL_BAND) / 2
for (i, j), m in cell_meta.items():
    sx, sy = m["span"]
    m["img"] = mol_png(m["mol"], m["span"])
    w_fx, h_fx = sx * scale / cell_w_in, sy * scale / cell_h_in
    m["extent"] = (0.5 - w_fx / 2, 0.5 + w_fx / 2, cy - h_fx / 2, cy + h_fx / 2)
    cell_axes[(i, j)].imshow(m["img"], extent=m["extent"], aspect="auto",
                             interpolation="lanczos", zorder=1)
print(f"scale = {scale:.4f} in/A  (cell {cell_w_in:.3f} x {cell_h_in:.3f} in; "
      f"canvas px {min(m['img'].width for m in cell_meta.values())}-"
      f"{max(m['img'].width for m in cell_meta.values())}, "
      f"effective dpi >= {min(m['img'].width / (m['extent'][1] - m['extent'][0]) / cell_w_in for m in cell_meta.values()):.0f})")


# ---------------------------------------------------------------- 自查
def qa(fig, info, cell_axes, cell_meta):
    """程序化自查（本环境无视觉通道，用几何/像素检查代替逐格目检）：
    1) 文字不溢出版心；2) 文字两两不碰撞（渲染器 window_extent 审计）；
    3) 每个分子 PNG 四边留白（无裁切）且着墨充分、显示密度 ≥300dpi；
    4) 渲染缓冲逐格：分子带着墨、角标带着墨、行色出现、
       且配体 id 文字与分子图像带不相交（角标不压结构）。"""
    import numpy as np
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    W, H = fig.get_size_inches() * fig.dpi
    problems = []
    texts = [t for t in fig.texts if t.get_text().strip()]
    for ax in fig.axes:
        texts += [t for t in ax.texts if t.get_text().strip()]
    boxes = []
    for t in texts:
        bb = t.get_window_extent(renderer=ren)
        boxes.append((t, bb))
        if bb.x0 < -2 or bb.x1 > W + 2 or bb.y0 < -2 or bb.y1 > H + 2:
            problems.append(f"text overflow: {t.get_text()[:38]!r} "
                            f"x[{bb.x0:.0f},{bb.x1:.0f}] vs W={W:.0f}")
    # 两两碰撞审计（不同 text artist 的 window_extent 不得相交）
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            ta, ba = boxes[a]
            tb, bb2 = boxes[b]
            ix = min(ba.x1, bb2.x1) - max(ba.x0, bb2.x0)
            iy = min(ba.y1, bb2.y1) - max(ba.y0, bb2.y0)
            if ix > 0.5 and iy > 0.5:
                problems.append(f"text collision: {ta.get_text()[:22]!r} vs "
                                f"{tb.get_text()[:22]!r} "
                                f"({ix:.1f}x{iy:.1f}px)")
    ok_ov = not any("overflow" in p for p in problems)
    ok_col = not any("collision" in p for p in problems)
    print(f"QA text-overflow: {'OK' if ok_ov else 'FAIL'}; "
          f"text-collision: {'OK' if ok_col else 'FAIL'}")
    for p in problems:
        print("  " + p)
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(int)
    Hb, Wb, _ = buf.shape
    hex2rgb = lambda hx: tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
    report = []
    for i, (label, _, color) in enumerate(ARMS):
        cells, _ = info[label]
        for j, tier in enumerate(TIERS):
            m = cell_meta[(i, j)]
            lig, vina, q, mol = cells[tier]
            # --- 分子 PNG 本体：留白 + 着墨
            arr = np.asarray(m["img"].convert("L"))
            mask = arr < 245
            ys, xs = np.where(mask)
            if len(xs) == 0:
                problems.append(f"BLANK mol image {label}/{tier}")
                continue
            h, w = arr.shape
            marg = dict(l=xs.min(), r=w - 1 - xs.max(),
                        t=ys.min(), b=h - 1 - ys.max())
            frac = mask.mean()
            if min(marg.values()) < 6:
                problems.append(f"mol clipped {label}/{tier}: {marg}")
            if not (0.008 <= frac <= 0.55):   # 下界：小分子在统一比例尺下合法
                problems.append(f"mol ink frac out of range {label}/{tier}: {frac:.3f}")
            # --- 显示密度（栅格 ≥300dpi）
            dpi_eff = m["img"].width / ((m["extent"][1] - m["extent"][0]) * cell_w_in)
            if dpi_eff < 300:
                problems.append(f"mol raster dpi {label}/{tier}: {dpi_eff:.0f}")
            # --- 渲染缓冲逐格（buffer 顶原点行序：先换算行区间，再翻成底原点）
            ax = cell_axes[(i, j)]
            bb = ax.get_window_extent(ren)
            x0, x1 = int(bb.x0), int(bb.x1)
            y0, y1 = int(bb.y0), int(bb.y1)
            cell = buf[max(Hb - y1, 0):Hb - y0, x0:x1][::-1]
            ch, cw, _ = cell.shape
            ex0, ex1, ey0, ey1 = m["extent"]
            mol_band = cell[int(ch * ey0):int(ch * ey1),
                            int(cw * ex0):int(cw * ex1)]
            mol_ink = (mol_band.mean(2) < 200).mean()
            ann_band = cell[:int(ch * 0.215)]      # 角标带（Vina/QED/分隔线）
            ann_ink = (ann_band.mean(2) < 160).mean()
            tgt = np.array(hex2rgb(color))
            cb = cell[:int(ch * 0.22)].reshape(-1, 3)
            dist = np.abs(cb - tgt).sum(1)
            spread = cb.max(1) - cb.min(1)         # 排除灰阶抗锯齿噪声
            near = int(((dist < 60) & (spread > 20)).sum())
            # id 文字底边必须高于分子 extent 顶（axes 分率），即不压结构
            ib = m["id_t"].get_window_extent(ren)
            id_bottom_frac = (ib.y0 - y0) / (y1 - y0)
            good = (mol_ink > 0.004 and ann_ink > 0.002 and near > 40
                    and id_bottom_frac > ey1 + 0.01)
            if not good:
                problems.append(f"cell {label}/{tier}: mol_ink={mol_ink:.4f} "
                                f"ann_ink={ann_ink:.4f} color_px={near} "
                                f"id_bottom={id_bottom_frac:.3f} vs top={ey1:.3f}")
            report.append(f"  {label}/{tier}: mol_ink={mol_ink:.3f} "
                          f"ann_ink={ann_ink:.3f} color_px={near:4d} "
                          f"id_bottom={id_bottom_frac:.2f} dpi={dpi_eff:.0f} "
                          f"margins(lrtb)={marg['l']}/{marg['r']}/{marg['t']}/{marg['b']}")
    print("QA cells (rendered buffer):\n" + "\n".join(report))
    print("QA verdict:", "PASS" if not problems else f"FAIL ({len(problems)})")
    return problems


problems = qa(fig, info, cell_axes, cell_meta)
save(fig, "fig_famdiff_cases", sub="audit_figs", dpi=600)
assert not problems, "QA failed; fix layout before submitting"

# 控制台复核表（汇报用）
print(f"pocket={POCKET}")
for label, _, _ in ARMS:
    cells, n = info[label]
    row = [f"{t}:{cells[t][0]} Vina={cells[t][1]:.2f} QED={cells[t][2]:.2f}"
           for t in TIERS]
    print(f"{label:9s} n={n:2d}  " + "  ".join(row))
