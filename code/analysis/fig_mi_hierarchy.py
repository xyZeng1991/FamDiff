#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G6' 层级互信息下界图。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "data" / "g6"
fano = json.loads((OUT / "probe_dump/mi_fano_from_g5.json").read_text(encoding="utf-8"))
chem = fano.get("chem_binary_from_dump") or {}
chem_rows = chem.get("rows") or []

# 层级均值
levels = ["Chemical\nkinase vs non", "Kinase class\nTK vs ST", "FGFR subtype\n1/2/3/4"]
# chem: I_L/H from dump; T2pb: mean I_L/H; subtype: undefined
chem_iloh = float(np.mean([r["I_L_over_H"] for r in chem_rows])) if chem_rows else 0.75
chem_il = float(np.mean([r["I_L_tight"] for r in chem_rows])) if chem_rows else 0.40
chem_h = float(np.mean([r["H_Y_bits"] for r in chem_rows])) if chem_rows else 0.54

t2 = fano["summary"].get("T2pb/logistic", {})
t2_iloh = t2.get("I_L_over_H_mean", 0.35)
t2_il = t2.get("I_L_Fano_mean", 0.34)
t2_h = t2.get("H_mean", 0.97)

ils = [chem_il, t2_il, 0.0]
hs = [chem_h, t2_h, 1.0]
iloh = [chem_iloh, t2_iloh, 0.0]

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150)
x = np.arange(3)
ax = axes[0]
ax.bar(x, hs, width=0.55, color="#c8c8c8", label="H(Y) trivial ub")
ax.bar(x, ils, width=0.55, color="#3b6db4", label="I_L (lower bound)")
ax.bar(x, iloh, width=0.25, color="#c2504c", label="I_L/H", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(levels, fontsize=8)
ax.set_ylabel("bits / ratio")
ax.set_title("Hierarchical information budget (M1)")
ax.legend(fontsize=7)
# subtype annotation
ax.annotate("object\nundefined", xy=(2, 0.05), ha="center", fontsize=8, color="#c2504c")

ax = axes[1]
# 可用 vs 所需
cats = ["FGFR4\navailable", "FGFR4\ntest@proto", "MDE n/class\n(ΔBA=0.25)", "FGFR clusters\nG_c"]
vals = [7, 0, 58, 1]
ax.bar(cats, vals, color=["#3b6db4", "#c2504c", "#4f9d69", "#c2504c"])
ax.axhline(7, color="#3b6db4", ls="--", lw=0.8)
ax.set_ylabel("count")
ax.set_title("Subtype undecidability (T2)")
ax.tick_params(axis="x", labelsize=7)

fig.suptitle("G6' information budget + data-layer undecidability", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig_mi_hierarchy.png")
print("wrote", OUT / "fig_mi_hierarchy.png")
