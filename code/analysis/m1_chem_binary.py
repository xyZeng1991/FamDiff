#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 T1p dump 合并为 {kinase, non_kinase} 化学大类二分类，算 I_L（零重训）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "data" / "g6" / "probe_dump"
EPS = 1e-12


def h_binary(e: float) -> float:
    if e <= 0.0 or e >= 1.0:
        return 0.0
    return float(-(e * np.log2(e) + (1.0 - e) * np.log2(1.0 - e)))


def empirical_H(y):
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log2(p)).sum())


def ce_bits(p, y):
    p = np.clip(p, EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float((-np.log2(p[np.arange(len(y)), y])).mean())


def main() -> int:
    rows = []
    for npz_path in sorted((OUT / "T1p").glob("proba_*.npz")):
        d = np.load(npz_path, allow_pickle=True)
        labels = [str(x) for x in d["labels"]]
        # labels order from TaskDataset: other_rtk, non_rtk_kinase, non_kinase
        li = {lab: i for i, lab in enumerate(labels)}
        y3 = d["y_true"]
        # kinase = other_rtk + non_rtk_kinase
        y2 = np.where(y3 == li["non_kinase"], 0, 1)
        p3 = d["proba"].astype(np.float64)
        p2 = np.stack([
            p3[:, li["non_kinase"]],
            p3[:, li["other_rtk"]] + p3[:, li["non_rtk_kinase"]],
        ], axis=1)
        pred = p2.argmax(axis=1)
        H = empirical_H(y2)
        ce = ce_bits(p2, y2)
        err = float((pred != y2).mean())
        fano = h_binary(err) + err * np.log2(1.0)  # K=2 => log2(1)=0
        i_L = H - min(ce, fano)
        # balanced acc for G5-comparable reading
        rec = []
        for c in (0, 1):
            m = y2 == c
            rec.append(float((pred[m] == c).mean()) if m.any() else float("nan"))
        rows.append({
            "source": npz_path.name,
            "task": "T_chem_kinase_vs_non",
            "H_Y_bits": H,
            "CE_bits": ce,
            "fano_H_ub_bits": fano,
            "I_L_tight": i_L,
            "I_L_over_H": i_L / H if H > 0 else float("nan"),
            "error_rate": err,
            "acc": 1 - err,
            "balanced_acc": float(np.nanmean(rec)),
            "recall_non_kinase": rec[0],
            "recall_kinase": rec[1],
            "n": int(len(y2)),
        })
        print(f"[CHEM] {npz_path.name} bal_acc={rows[-1]['balanced_acc']:.4f} "
              f"I_L={i_L:.4f}/{H:.4f} bits", flush=True)

    out = {
        "caliber": "class-coarsening of T1p dump predict_proba; zero refit; "
                    "empirical H + raw error Fano (K=2)",
        "rows": rows,
    }
    path = OUT / "mi_bounds_chem_binary.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
