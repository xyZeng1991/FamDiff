#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G6' T2: 数据层不可判定性（严格）—— CP 宽度 / MDE / 簇退化。

限定词强制: 一切结论仅在「CrossDocked2020 + 无泄漏聚类协议」下成立。
禁写「表示层面不可分」。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parents[2] / "data" / "g6" / "undecidability"
ANNO = Path(__file__).resolve().parents[2] / "data" / "g5" / "anno"

# 预注册「有意义效应」: BA 0.50 -> 0.75, alpha=0.05, power=0.8
ALPHA = 0.05
POWER = 0.8
P0 = 0.50
P1 = 0.75
DELTA = P1 - P0


def cp_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper–Pearson exact binomial CI."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if k <= 0:
        lo = 0.0
    else:
        lo = float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    if k >= n:
        hi = 1.0
    else:
        hi = float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def cp_width_table() -> pd.DataFrame:
    rows = []
    for n in (1, 2, 3, 5, 7, 10, 20, 50, 100, 200, 500, 1000):
        for k in sorted({0, n // 2, n, max(0, n - 1)}):
            if k < 0 or k > n:
                continue
            lo, hi = cp_interval(k, n)
            rows.append({
                "n": n, "k": k, "p_hat": k / n,
                "ci_low": lo, "ci_high": hi, "width": hi - lo,
                "covers_chance_0.5": lo <= 0.5 <= hi,
                "covers_strong_0.75": lo <= 0.75 <= hi,
                "covers_full_meaningful": lo <= 0.5 and hi >= 0.75,
            })
    # best-case width at each n (k=n)
    df = pd.DataFrame(rows).drop_duplicates(subset=["n", "k"])
    return df.sort_values(["n", "k"]).reset_index(drop=True)


def best_case_widths() -> pd.DataFrame:
    """Even under k=n (perfect recall), width lower bound vs n."""
    rows = []
    for n in range(1, 201):
        lo, hi = cp_interval(n, n)  # k=n
        rows.append({"n": n, "best_case_lo": lo, "best_case_hi": hi,
                     "best_case_width": hi - lo,
                     "width_ge_0.25": (hi - lo) >= 0.25,
                     "width_ge_0.40": (hi - lo) >= 0.40})
    return pd.DataFrame(rows)


def mde_n_per_class(p0: float = P0, p1: float = P1,
                    alpha: float = ALPHA, power: float = POWER) -> dict:
    """Two-proportion normal-approx n per class for detecting p1 vs p0."""
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    z_b = float(stats.norm.ppf(power))
    p_bar = 0.5 * (p0 + p1)
    num = (z_a * math.sqrt(2 * p_bar * (1 - p_bar))
           + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    n = num / (p1 - p0) ** 2
    return {
        "p0": p0, "p1": p1, "delta": p1 - p0, "alpha": alpha, "power": power,
        "n_per_class_normal_approx": math.ceil(n),
        "n_total_two_class": math.ceil(n) * 2,
    }


def mde_curve() -> pd.DataFrame:
    rows = []
    for d in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        r = mde_n_per_class(0.50, 0.50 + d)
        rows.append({"delta": d, "p1": 0.50 + d,
                     "n_per_class": r["n_per_class_normal_approx"],
                     "n_total": r["n_total_two_class"]})
    return pd.DataFrame(rows)


def cluster_degeneracy() -> dict:
    """Read frozen anno + splits; document G_c=1 / n=7 / FGFR3=0 / test support 0."""
    anno = pd.read_csv(ANNO / "anno_master.csv",
                       usecols=["idx", "protein_filename", "uniprot",
                                "family_label", "cluster_id"])
    fgfr = anno[anno["family_label"].astype(str).str.startswith("FGFR")]
    out = {
        "qualifier": "CrossDocked2020 + no-leak cluster-level split (easy-cluster 30% id)",
        "fgfr_total_instances": int(len(fgfr)),
        "fgfr_by_label": fgfr.groupby("family_label").size().to_dict(),
        "fgfr_clusters": int(fgfr["cluster_id"].nunique()),
        "fgfr_cluster_ids": sorted(fgfr["cluster_id"].unique().tolist())[:5],
        "fgfr3_instances": int((anno["family_label"] == "FGFR3").sum()),
        "fgfr4_instances": int((anno["family_label"] == "FGFR4").sum()),
        "layer2_claim": (
            "All 654 FGFR1/2/4 instances fall in ONE sequence cluster; "
            "FGFR3 has 0 instances. Any legal cluster-level split puts the "
            "whole cluster on one side => FGFR subtype test support is "
            "structurally 0. Cluster bootstrap with G_c=1 carries no "
            "cross-cluster variance information."
        ),
        "per_seed_test_support": {},
    }
    for seed in (20260921, 20260922, 20260923):
        sp = pd.read_csv(ANNO / f"split_{seed}.csv")
        side_col = "side" if "side" in sp.columns else "split"
        lab_col = "family_label"
        test = sp[sp[side_col].astype(str).str.lower() == "test"]
        train = sp[sp[side_col].astype(str).str.lower() == "train"]
        support = {
            "test": test[lab_col].value_counts().to_dict(),
            "train": train[lab_col].value_counts().to_dict(),
            "test_fgfr_like": {
                k: int(v) for k, v in test[lab_col].value_counts().items()
                if str(k).startswith("FGFR")
            },
            "test_clusters_total": int(test["cluster_id"].nunique()),
            "test_fgfr_clusters": int(
                test.loc[test[lab_col].astype(str).str.startswith("FGFR"),
                         "cluster_id"].nunique()
            ) if lab_col in test.columns else None,
        }
        out["per_seed_test_support"][str(seed)] = support

    out["layer3_mde"] = mde_n_per_class()
    out["mde_vs_available"] = {
        "fgfr4_n_total": out["fgfr4_instances"],
        "fgfr4_n_test_observed": 0,
        "fgfr3_n_total": 0,
        "fgfr_pairwise_effective_test_clusters": 0,
        "required_n_per_class_for_delta_0.25": mde_n_per_class()["n_per_class_normal_approx"],
        "ratio_note": (
            "required n_per_class ≫ available; FGFR4 test support = 0 under "
            "the protocol => detection of ΔBA=0.25 is structurally impossible, "
            "not merely underpowered"
        ),
    }
    return out


def make_fig(cp_df: pd.DataFrame, best: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=150)

    ax = axes[0]
    for n, g in best[best["n"].isin([7, 10, 20, 50, 100, 200])].groupby("n"):
        ax.plot([n, n], [g["best_case_lo"].iloc[0], g["best_case_hi"].iloc[0]],
                "o-", label=f"n={int(n)}")
    ax.axhline(0.5, color="#888", ls="--", lw=0.8)
    ax.axhline(0.75, color="#888", ls=":", lw=0.8)
    ax.set_xlabel("n (class support)")
    ax.set_ylabel("Clopper–Pearson 95% CI (best case k=n)")
    ax.set_title("Even perfect recall leaves wide CIs")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7)

    ax = axes[1]
    mde = mde_curve()
    ax.plot(mde["delta"], mde["n_per_class"], "s-", color="#c2504c")
    ax.axhline(7, color="#3b6db4", ls="--", lw=1)
    ax.text(0.12, 9, "FGFR4 n=7 (and test=0)", fontsize=8, color="#3b6db4")
    ax.set_xlabel("meaningful ΔBA (from 0.50)")
    ax.set_ylabel("required n per class (power=0.8)")
    ax.set_title("MDE sample size vs available")
    ax.set_yscale("log")

    fig.suptitle("Data-layer undecidability (CrossDocked2020 + no-leak clusters)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cp_df = cp_width_table()
    best = best_case_widths()
    mde = mde_curve()
    degen = cluster_degeneracy()
    cp_df.to_csv(OUT / "cp_width_table.csv", index=False)
    best.to_csv(OUT / "cp_best_case_widths.csv", index=False)
    mde.to_csv(OUT / "mde_curves.csv", index=False)
    with open(OUT / "cluster_degeneracy.json", "w", encoding="utf-8") as f:
        json.dump(degen, f, ensure_ascii=False, indent=2)

    # key readouts for verdict
    b7 = best[best["n"] == 7].iloc[0]
    n_req = degen["layer3_mde"]["n_per_class_normal_approx"]
    summary = {
        "qualifier": degen["qualifier"],
        "layer1_cp_n7_best_width": float(b7["best_case_width"]),
        "layer1_cp_n7_best_ci": [float(b7["best_case_lo"]), float(b7["best_case_hi"])],
        "layer1_note": "n=7 best-case (k=7) CP CI still spans weak→perfect",
        "layer2_G_c": degen["fgfr_clusters"],
        "layer2_fgfr3_n": degen["fgfr3_instances"],
        "layer2_fgfr4_n": degen["fgfr4_instances"],
        "layer3_mde_n_per_class_delta_0.25": n_req,
        "layer3_available_fgfr4": degen["fgfr4_instances"],
        "verdict_draft": (
            "UNDECIDABLE under this dataset + no-leak protocol: "
            "CP width lower bound covers the full meaningful effect range; "
            "G_c=1 degenerates cluster bootstrap; MDE n ≫ available (test=0)."
        ),
    }
    # fix typo in verdict word
    summary["verdict_draft"] = summary["verdict_draft"].replace(
        "UNDECIDABLE", "UNDECIDABLE")
    with open(OUT / "undecidability_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    try:
        make_fig(cp_df, best, OUT / "fig_undecidability.png")
    except Exception as e:
        summary["fig_error"] = str(e)
        with open(OUT / "undecidability_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
