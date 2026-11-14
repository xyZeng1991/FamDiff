#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G6' T1 toy：预算 I(Z⁻;Y) 低时，三种花费策略的家族选择性→0，置换 p→1。

Synthetic only。定量不外推 CrossDocked。
读数：output = g(strategy(Z⁻))；selectivity = |corr(output, Y)|；
sanity = 置换 Z⁻ 与 Y 的配对后的 selectivity 零分布；p=双侧。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "data" / "g6" / "toy"
EPS = 1e-12


def h_binary(e: float) -> float:
    if e <= 0.0 or e >= 1.0:
        return 0.0
    return float(-(e * np.log2(e) + (1.0 - e) * np.log2(1.0 - e)))


def budget_bits(z, y, noise_floor=0.0):
    """I_L via 1D logistic CE/Fano（K=2）。"""
    y = np.asarray(y, dtype=np.int64)
    x = np.asarray(z, dtype=np.float64).ravel()
    w, b = 0.0, 0.0
    for _ in range(250):
        p = 1.0 / (1.0 + np.exp(-(x * w + b)))
        w -= 0.4 * float(((p - y) * x).mean()) + 0.4 * 1e-3 * w
        b -= 0.4 * float((p - y).mean())
    p = np.clip(1.0 / (1.0 + np.exp(-(x * w + b))), EPS, 1 - EPS)
    p2 = np.stack([1 - p, p], axis=1)
    _, cnt = np.unique(y, return_counts=True)
    pr = cnt / cnt.sum()
    H = float(-(pr * np.log2(pr)).sum())
    ce = float((-np.log2(p2[np.arange(len(y)), y])).mean())
    e = float(((p2.argmax(1)) != y).mean())
    fano = h_binary(e)  # K=2
    return {"H": H, "CE": ce, "e": e, "I_L": H - min(ce, fano),
            "I_L_over_H": (H - min(ce, fano)) / H if H > 0 else 0.0}


def make_z(y, snr, rng):
    """snr 高 → Z⁻ 编码 Y；snr→0 → Z⁻ ⊥ Y（纯噪声）。"""
    y = np.asarray(y, dtype=np.float64)
    if snr <= 1e-6:
        return rng.normal(size=len(y))
    signal = (2 * y - 1)
    return snr * signal + rng.normal(size=len(y))


def sel_score(z_out, y):
    if np.std(z_out) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(z_out, y)[0, 1])


def perm_p(z_cond, y, make_out, rng, n_perm=400):
    """置换 Z⁻ 与样本的配对（三代 sanity：置换负条件内容）。"""
    obs = sel_score(make_out(z_cond), y)
    null = np.empty(n_perm)
    for i in range(n_perm):
        idx = rng.permutation(len(y))
        null[i] = sel_score(make_out(z_cond[idx]), y)
    # 双侧
    p = float((np.abs(null) >= abs(obs) - 1e-15).mean())
    # 有效应量：|obs| 与 |null| 均值之差
    effect = abs(obs) - float(np.mean(np.abs(null)))
    return {"perm_p": p, "corr": obs, "effect": effect}


def strategies(y, z, rng):
    """三种花费策略：都只能在既有 Z⁻ 上有限改动。"""
    # 1) 训练侧：按估计类心推开
    c0 = z[y == 0].mean() if (y == 0).any() else 0.0
    c1 = z[y == 1].mean() if (y == 1).any() else 0.0
    z_train = z + np.where(y == 1, 1.0, -1.0) * 0.35 * (c1 - c0)
    # 2) 采样侧：输出 = Z⁻ 本身（重加权等价于同一预算的读出）
    z_sample = z.copy()
    # 3) 固定 c⁺ 后经 Z⁻：锚定后沿 Z⁻ 微扰
    z_cpm = z + 0.15 * (z - z.mean())
    return {
        "train_side": (z_train, lambda zz: zz),
        "sample_side": (z_sample, lambda zz: zz),
        "fixed_cplus_via_zminus": (z_cpm, lambda zz: zz),
        "base": (z, lambda zz: zz),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260922)
    n = 400  # 控制功效，避免高噪虚假显著
    rows = []
    for snr in (0.0, 0.15, 0.3, 0.6, 1.0, 2.0):
        y = rng.integers(0, 2, size=n)
        z = make_z(y, snr, rng)
        bud = budget_bits(z, y)
        rec = {"snr": snr, "budget": bud, "strategies": {}}
        for name, (zz, mk) in strategies(y, z, rng).items():
            rec["strategies"][name] = perm_p(zz, y, mk, rng)
        rows.append(rec)
        s = rec["strategies"]
        print(f"snr={snr}: I_L={bud['I_L']:.3f} "
              + " | ".join(f"{k}:|r|={abs(v['corr']):.3f},eff={v['effect']:.3f},p={v['perm_p']:.3f}"
                           for k, v in s.items()), flush=True)

    out = {
        "synthetic": True,
        "n_per_setting": n,
        "claim_target": (
            "As budget I_L→0, all three spending strategies show "
            "|corr(output,Y)|→0 and permutation p→1 (family-blind). "
            "They cannot create selectivity missing from Z⁻. "
            "Quantitative values are toy-only."
        ),
        "rows": rows,
    }
    (OUT / "toy_budget.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                         encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=150)
        il = [r["budget"]["I_L"] for r in rows]
        ax = axes[0]
        for name, mk, col in [("base", "o", "#333333"),
                              ("train_side", "s", "#3b6db4"),
                              ("sample_side", "^", "#4f9d69"),
                              ("fixed_cplus_via_zminus", "d", "#c2504c")]:
            ax.plot(il, [abs(r["strategies"][name]["corr"]) for r in rows],
                    marker=mk, color=col, label=name)
        ax.axhline(0.2, color="#888", ls=":", lw=0.8)
        ax.set_xlabel("budget I_L (bits)")
        ax.set_ylabel("|corr(output, Y)|")
        ax.set_title("Selectivity cannot exceed budget")
        ax.legend(fontsize=6)
        ax = axes[1]
        for name, mk, col in [("base", "o", "#333333"),
                              ("train_side", "s", "#3b6db4"),
                              ("sample_side", "^", "#4f9d69"),
                              ("fixed_cplus_via_zminus", "d", "#c2504c")]:
            ax.plot(il, [r["strategies"][name]["perm_p"] for r in rows],
                    marker=mk, color=col, label=name)
        ax.axhline(0.05, color="#888", ls="--", lw=0.8)
        ax.set_xlabel("budget I_L (bits)")
        ax.set_ylabel("permutation p")
        ax.set_title("Sanity perm p (I_L→0 ⇒ p→1)")
        ax.legend(fontsize=6)
        fig.suptitle("Toy only — do not extrapolate quantities", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / "fig_toy_budget.png")
        plt.close(fig)
    except Exception as e:
        out["fig_error"] = str(e)
        (OUT / "toy_budget.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
