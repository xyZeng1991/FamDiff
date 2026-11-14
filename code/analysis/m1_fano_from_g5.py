#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 G5 冻结混淆矩阵计算 Fano 侧 I 下界（无需 predict_proba）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R = json.load(open(Path(__file__).resolve().parents[2] / "data" / "g5" / "probe_results" / "results.json"))
OUT = Path(__file__).resolve().parents[2] / "data" / "g6" / "probe_dump"
EPS = 1e-12


def h_binary(e: float) -> float:
    if e <= 0.0 or e >= 1.0:
        return 0.0
    return float(-(e * np.log2(e) + (1.0 - e) * np.log2(1.0 - e)))


def from_conf(conf):
    conf = np.asarray(conf, dtype=np.float64)
    n = conf.sum()
    row = conf.sum(1)
    p = row / n
    H = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    correct = float(np.trace(conf))
    e = 1.0 - correct / n
    k = conf.shape[0]
    fano = float(h_binary(e) + e * np.log2(max(k - 1, 1)))
    return {
        "H_Y_bits": H, "error_rate": e, "K": k, "fano_H_ub_bits": fano,
        "I_L_from_Fano": H - fano,
        "I_trivial_ub": H,
        "I_L_over_H": (H - fano) / H if H > 0 else float("nan"),
        "n": int(n),
        "support": row.astype(int).tolist(),
    }


rows = []
for tk in ("T1p", "T2pb", "T3pb", "T4"):
    if tk not in R.get("tasks", {}):
        continue
    for model in ("logistic", "mlp"):
        node = R["tasks"][tk].get(model)
        if not node:
            continue
        for row in node.get("per_seed", []):
            b = from_conf(row["confusion_test"])
            b.update({
                "task": tk, "model": model, "seed": row["seed"],
                "g5_balanced_acc": row["acc"],
                "source": "G5 confusion_test → Fano I_L",
            })
            rows.append(b)
            print(f"{tk} {model} s{row['seed']} bacc={row['acc']:.4f} "
                  f"I_L_Fano={b['I_L_from_Fano']:.4f} H={b['H_Y_bits']:.4f}", flush=True)

# 层级汇总
summary = {}
for tk in ("T1p", "T2pb"):
    for model in ("logistic", "mlp"):
        sel = [r for r in rows if r["task"] == tk and r["model"] == model]
        if not sel:
            continue
        summary[f"{tk}/{model}"] = {
            "I_L_Fano_mean": float(np.mean([r["I_L_from_Fano"] for r in sel])),
            "I_L_Fano_min": float(np.min([r["I_L_from_Fano"] for r in sel])),
            "I_L_Fano_max": float(np.max([r["I_L_from_Fano"] for r in sel])),
            "H_mean": float(np.mean([r["H_Y_bits"] for r in sel])),
            "I_L_over_H_mean": float(np.mean([r["I_L_over_H"] for r in sel])),
        }

# 化学大类（已 dump 合并）
chem_path = OUT / "mi_bounds_chem_binary.json"
chem = json.loads(chem_path.read_text(encoding="utf-8")) if chem_path.is_file() else None

out = {
    "caliber": ("Fano I_L = H(Y) - h(e) - e*log2(K-1) from G5 confusion_test; "
                "no CE (no proba); trivial ub I<=H(Y)"),
    "rows": rows,
    "summary": summary,
    "chem_binary_from_dump": chem,
}
(OUT / "mi_fano_from_g5.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
print(json.dumps(summary, indent=2))
