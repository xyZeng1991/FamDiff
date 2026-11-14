#!/usr/bin/env python
# deploy/main_table_v1.py -- six-way selectivity main table v1.0 builder.
# Combines gated baseline_sel_summary.csv (4 baselines) with armC per-seed
# stats computed from cluster panels (panel_r1.csv for s2021; dock/parts for
# s2022/s2023), applies the same molecule validity gate, runs seed-level
# non-paired Welch t tests (armC vs each baseline) with BH correction, and
# writes selectivity_main_table.md + selectivity_main_table_stats.csv.
#
# Direction (frozen): Sel_norm = z_FGFR2 - z_off ; LOWER = more FGFR2-ward.
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

RUN = "/data/home/$USER/run"
BASE = os.path.join(RUN, "data/baseline_sel")
OUT = os.path.join(RUN, "eval")
FAMILIES = ("FGFR1", "FGFR2", "FGFR3", "FGFR4")
OFF = ("FGFR1", "FGFR3", "FGFR4")
MODEL_LABEL = {"diffsbdd": "DiffSBDD", "molcraft": "MolCRAFT", "flowr": "FLOWR",
               "p2mol": "Pocket2Mol", "armC": "armC (ours: TargetDiff-FGFR2)"}
MIN_HEAVY = 8


def load_params():
    with open(os.path.join(RUN, "data/armB_gen/calib/calib_result.json")) as f:
        return json.load(f)["params"]


def load_validity(model, seed):
    p = os.path.join(BASE, "validity", "%s_%s_heavy.json" % (model, seed))
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)["ligands"]


def load_rows(path, col):
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rec = (row.get("receptor") or "").strip().upper()
            if rec not in FAMILIES:
                continue
            try:
                sc = float(row[col])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(sc):
                continue
            rows.setdefault(row["ligand"], {})[rec] = sc
    return rows


def seed_stats(rows, params, heavy):
    scalars, scalars_max = [], []
    raw = {F: [] for F in FAMILIES}
    n_drop = 0
    for lig, s in rows.items():
        if any(F not in s for F in FAMILIES):
            continue
        if heavy is not None:
            n_h = heavy.get(lig)
            if n_h is None or n_h < MIN_HEAVY:
                n_drop += 1
                continue
        z = {F: (s[F] - params[F]["mu"]) / params[F]["sigma"] for F in FAMILIES}
        scalars.append(float(np.mean([z["FGFR2"] - z[X] for X in OFF])))
        scalars_max.append(float(z["FGFR2"] - max(z[X] for X in OFF)))
        for F in FAMILIES:
            raw[F].append(s[F])
    return {"n_complete": len(scalars), "n_dropped_validity": n_drop,
            "sel_scalar": float(np.mean(scalars)) if scalars else None,
            "sel_scalar_std_lig": float(np.std(scalars)) if scalars else None,
            "sel_scalar_max": float(np.mean(scalars_max)) if scalars else None,
            "raw": {F: (float(np.mean(raw[F])) if raw[F] else None) for F in FAMILIES}}


def armc_sources(seed):
    if seed == "s2021":
        return [os.path.join(RUN, "data/armB_gen_v2/panel_r1.csv")]
    return sorted(glob.glob(os.path.join(
        RUN, "data/armC_sel_%s/dock/parts/*.csv" % seed[1:])))


def armc_rows(seed, col):
    rows = {}
    srcs = armc_sources(seed)
    n_files = 0
    for p in srcs:
        n_files += 1
        for lig, s in load_rows(p, col).items():
            d = rows.setdefault(lig, {})
            for k, v in s.items():
                d[k] = v   # later files overwrite; parts are unique by (lig,rec)
    return rows, n_files


def main():
    params = load_params()
    with open(os.path.join(OUT, "baseline_sel_summary.csv")) as f:
        bl = list(csv.DictReader(f))
    seeds = ["s2021", "s2022", "s2023"]

    # baselines from gated summary
    table = {}
    for row in bl:
        m = row["model"]
        if row["seed"] not in seeds or not row["sel_scalar_mean"]:
            continue
        table.setdefault(m, {})[row["seed"]] = {
            "sel_scalar": float(row["sel_scalar_mean"]),
            "sel_scalar_max": float(row["sel_scalar_max"]),
            "n_complete": int(row["n_complete_panels"]),
            "n_dropped_validity": int(row["n_dropped_validity"]),
        }

    # armC: minimize-column convention (matches panel_r1 schema); report score-col check too
    for seed in seeds:
        rows, nf = armc_rows(seed, "minimize")
        st = seed_stats(rows, params, load_validity("armC", seed))
        table.setdefault("armC", {})[seed] = st
        st["n_files"] = nf
        print("[armC] %s files=%d n_complete=%d dropped=%d scalar=%+.4f max=%+.4f raw=%s"
              % (seed, nf, st["n_complete"], st["n_dropped_validity"],
                 st["sel_scalar"], st["sel_scalar_max"],
                 {k: round(v, 2) for k, v in st["raw"].items()}))
        if seed != "s2021":  # column sanity check on parts
            rows_s, _ = armc_rows(seed, "score")
            st_s = seed_stats(rows_s, params, load_validity("armC", seed))
            print("[armC] %s score-col scalar=%+.4f (minimize=%+.4f)"
                  % (seed, st_s["sel_scalar"], st["sel_scalar"]))

    # model-level aggregation + Welch vs armC
    order = ["p2mol", "molcraft", "flowr", "diffsbdd", "armC"]
    lines = []
    stats_rows = []
    pvals, pvals_max = {}, {}
    for m in order:
        if m == "armC" or m not in table:
            continue
        a = [table["armC"][s]["sel_scalar"] for s in seeds if table["armC"].get(s)]
        b = [table[m][s]["sel_scalar"] for s in seeds if table.get(m, {}).get(s)]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        pvals[m] = (t, p, float(np.mean(a) - np.mean(b)))
        am = [table["armC"][s]["sel_scalar_max"] for s in seeds if table["armC"].get(s)]
        bm = [table[m][s]["sel_scalar_max"] for s in seeds if table.get(m, {}).get(s)]
        tm, pm = stats.ttest_ind(am, bm, equal_var=False)
        pvals_max[m] = (tm, pm, float(np.mean(am) - np.mean(bm)))

    def bh_map(pv):
        ms = sorted(pv, key=lambda k: pv[k][1])
        n = len(ms)
        qv = [None] * n
        running = 1.0
        for k in range(n - 1, -1, -1):
            m = ms[k]
            running = min(running, pv[m][1] * n / (k + 1))
            qv[k] = running
        return {ms[k]: qv[k] for k in range(n)}

    bh = bh_map(pvals)
    bh_max = bh_map(pvals_max)

    for m in order:
        if m not in table:
            continue
        sts = [table[m][s] for s in seeds if table[m].get(s)]
        sc = [x["sel_scalar"] for x in sts]
        scm = [x["sel_scalar_max"] for x in sts]
        nc = [x["n_complete"] for x in sts]
        nd = [x.get("n_dropped_validity", 0) for x in sts]
        mean, sd = np.mean(sc), np.std(sc)
        mean_m, sd_m = np.mean(scm), np.std(scm)
        per = "/".join("%.3f" % v for v in sc)
        if m == "armC":
            stat_txt = "（参照）"
        else:
            t, p, d = pvals[m]
            stat_txt = "Δ=%+.3f t=%.2f p=%.3f q=%.3f" % (d, t, p, bh[m])
        lines.append("| **%s** | %s | **%.3f±%.3f** | %s | %.3f±%.3f | %d | %d | %s |"
                     % (MODEL_LABEL[m], per, mean, sd, stat_txt, mean_m, sd_m,
                        int(np.mean(nc)), sum(nd), m))
        stats_rows.append((m, per, round(mean, 4), round(sd, 4),
                           round(mean_m, 4), round(sd_m, 4),
                           "" if m == "armC" else "%.4f" % pvals[m][1],
                           "" if m == "armC" else "%.4f" % bh[m],
                           "" if m == "armC" else "%+.4f" % pvals[m][2],
                           "" if m == "armC" else "%.4f" % pvals_max[m][1],
                           "" if m == "armC" else "%.4f" % bh_max[m],
                           "" if m == "armC" else "%+.4f" % pvals_max[m][2]))

    md = []
    md.append("# 六方选择性主表（P1d · v1.0 · 2026-09-11 · 终版）")
    md.append("")
    md.append("> 状态：**QA 全关闭**——①dsb s2021 补完（并发现 s2021 生成退化，加分子级有效性门）"
              "②flowr s2023 受体塌陷重打 ③p2mol s2023 受体塌陷重打 ④**方向勘误**（见下）。")
    md.append("> 口径：Sel_scalar = mean(z_FGFR2 − z_off)（越低越偏 FGFR2）；每模型 3 种子、"
              "模型级 mean±std（跨种子）；原始对接协议=armC 冻结面板协议（vina ex=4、"
              "四受体、COM 平移、minimize 列；armC s2021 用同协议 minimize 列）；"
              "μ/σ=calib 冻结参数；分子级有效性门=重原子数≥%d（六方统一）。" % MIN_HEAVY)
    md.append("> 模型间口袋集不同源 → 种子级非配对 Welch t + BH。")
    md.append("")
    md.append("## 主表（两形并列，均「越低越偏 FGFR2」；统计列为 mean 形 Welch）")
    md.append("")
    md.append("| 模型 | s2021/s2022/s2023 | mean形 mean±std | Welch vs armC (mean形) | max形 mean±std | n/种子 | 门剔 | 键 |")
    md.append("|---|---|---|---|---|---|---|---|")
    md.extend(lines)
    md.append("")
    md.append("## ⚠️ 方向勘误（2026-09-11）")
    md.append("")
    md.append("- **越低（越负）越偏 FGFR2**——冻结稿定义 + 方向哨兵：实验最强调选择性化合物 "
              "lirafugratinib（5616×；FGFR4 侧、共价来源）取得最负 Sel_norm（-0.917，"
              "max 形）——仅方向核对，不构成校准证据。")
    md.append("- v0.9 临时版曾写「越高越偏 FGFR2 / armC 排名第一」——系方向笔误；数字本身无误，"
              "本版按冻结口径重述。")
    md.append("- **读数（两形并列，均为描述性）**：mean 形——除 P2MOL 外全部为正（平均面比较下处"
              "非选择性侧），armC 最正；max 形（冻结稿定义形，z_F2 − max(z_off)）——六方全部轻负"
              "（对最差兄弟面比较），P2MOL 最负、armC 中段。两形均**不构成量化选择性结论**："
              "校准 Spearman ρ=-0.10 未验证（n=5 功效下限 ρ≈0.9），且跨模型绝对比较与分子质量"
              "存在系统共变（模型质量序与 mean 形序同向），仅作描述性对照（冻结稿第 3 级降级口径）。")
    md.append("")
    md.append("## 数据与复现")
    md.append("")
    md.append("- 基线明细：`eval/baseline_sel_summary.csv`（含门剔计数与 max 形列）；"
              "armC 由 panel_r1.csv + armC_sel_2022/23 dock/parts 重算（deploy/main_table_v1.py）")
    md.append("- 有效性门数据：`data/baseline_sel/validity/*_heavy.json`（deploy/ligand_validity.py）")
    md.append("- 统计：种子级 Welch（3v3）+ Benjamini-Hochberg（4 对比）")
    md.append("")
    with open(os.path.join(OUT, "selectivity_main_table.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(OUT, "selectivity_main_table_stats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "per_seed", "scalar_mean", "scalar_sd",
                    "scalar_max_mean", "scalar_max_sd", "welch_p", "bh_q",
                    "delta_vs_armC", "welch_p_max", "bh_q_max", "delta_max_vs_armC"])
        for r in stats_rows:
            w.writerow(r)
    print("wrote selectivity_main_table.md + stats.csv")
    for m in order:
        if m in table:
            sts = [table[m][s] for s in seeds if table[m].get(s)]
            print("%-10s %s" % (m, ["%.3f" % x["sel_scalar"] for x in sts]))


if __name__ == "__main__":
    main()
