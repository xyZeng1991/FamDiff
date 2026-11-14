#!/usr/bin/env python
# deploy/baseline_sel_summary.py -- B-line P1c: aggregate 4-receptor panel
# CSVs of the four baselines into the paper-main-table feed.
#
# Metric (frozen, identical to sanity_permutation_test._sel_norm_panel /
# guided_sampling.sel_norm_panel):
#   z_fam = (score_fam - mu_fam) / sigma_fam     (mu/sigma from calib_result.json)
#   Sel_norm[X] = z_FGFR2 - z_X   for X in FGFR1/3/4   (lower = more FGFR2-ward)
#   Sel_scalar  = mean(Sel_norm[FGFR1,3,4])       (mean-form, chain convention)
#   Sel_scalar_max = z_FGFR2 - max(z_X)           (max-form per freeze doc §1)
# Per-seed value = mean over ligands with a complete numeric 4-receptor panel;
# model row = mean +/- std across the 3 seed-tags.
# QA gate (2026-09-11): molecule-level validity -- ligands with <8 heavy atoms
# (or unreadable SDFs) are excluded via ligand_validity.py JSONs; necessary
# because DiffSBDD s2021 produced single-atom outputs in 22/41 pockets
# (G2 validity 19.3% documented). Gate applied uniformly to all models.
# Output: eval/baseline_sel_summary.csv + eval/baseline_sel_summary.md
# (style aligned with the archived G2 master table).
# Usage: python baseline_sel_summary.py [--base .../baseline_sel] [--out-dir eval]
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

FAMILIES = ("FGFR1", "FGFR2", "FGFR3", "FGFR4")
OFF = ("FGFR1", "FGFR3", "FGFR4")
CALIB_FALLBACK = {
    "FGFR1": {"mu": -7.5619, "sigma": 0.6582},
    "FGFR2": {"mu": -9.0514, "sigma": 0.7671},
    "FGFR3": {"mu": -9.1981, "sigma": 0.7937},
    "FGFR4": {"mu": -7.3291, "sigma": 0.4695},
}
MODEL_LABEL = {"diffsbdd": "DiffSBDD", "molcraft": "MolCRAFT",
               "flowr": "FLOWR", "p2mol": "Pocket2Mol",
               "targetdiff": "TargetDiff(armC)"}


def load_params(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)["params"], path
    return {k: dict(v) for k, v in CALIB_FALLBACK.items()}, "embedded_fallback"


def load_panel(path):
    rows = {}
    n_bad = 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            lig = row.get("ligand")
            rec = (row.get("receptor") or "").strip().upper()
            if rec not in FAMILIES or not lig:
                continue
            try:
                sc = float(row["score"])
            except (TypeError, ValueError):
                n_bad += 1
                continue
            if not np.isfinite(sc):
                n_bad += 1
                continue
            rows.setdefault(lig, {})[rec] = sc
    return rows, n_bad


def load_validity(path):
    """{ligand_id: n_heavy}; -1 = unreadable SDF. None if file missing."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["ligands"]


def seed_stats(rows, params, heavy, min_heavy):
    sel_scalars = []
    sel_scalars_max = []
    per_iso = {X: [] for X in OFF}
    per_fam_score = {F: [] for F in FAMILIES}
    n_incomplete = 0
    n_dropped_validity = 0
    for lig, scores in rows.items():
        if any(F not in scores for F in FAMILIES):
            n_incomplete += 1
            continue
        if heavy is not None:
            n_h = heavy.get(lig)
            if n_h is None or n_h < min_heavy:   # missing/-1/<8 = invalid
                n_dropped_validity += 1
                continue
        z = {F: (scores[F] - params[F]["mu"]) / params[F]["sigma"]
             for F in FAMILIES}
        sel = {X: z["FGFR2"] - z[X] for X in OFF}
        sel_scalars.append(float(np.mean(list(sel.values()))))
        sel_scalars_max.append(float(z["FGFR2"] - max(z[X] for X in OFF)))
        for X in OFF:
            per_iso[X].append(sel[X])
        for F in FAMILIES:
            per_fam_score[F].append(scores[F])
    out = {"n_ligands": len(rows), "n_complete": len(sel_scalars),
           "n_incomplete": n_incomplete,
           "n_dropped_validity": n_dropped_validity,
           "validity_gate": heavy is not None}
    if sel_scalars:
        out["sel_scalar_mean"] = float(np.mean(sel_scalars))
        out["sel_scalar_std_lig"] = float(np.std(sel_scalars))
        out["sel_scalar_max_mean"] = float(np.mean(sel_scalars_max))
        for X in OFF:
            out["sel_norm_%s" % X] = float(np.mean(per_iso[X]))
        for F in FAMILIES:
            out["score_%s" % F] = float(np.mean(per_fam_score[F]))
    return out


def fmt(v, nd=3):
    if v is None:
        return "—"
    return ("%.*f" % (nd, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/data/home/$USER/run/data/baseline_sel")
    ap.add_argument("--models", default="diffsbdd,molcraft,flowr,p2mol")
    ap.add_argument("--seeds", default="s2021,s2022,s2023")
    ap.add_argument("--calib",
                    default="/data/home/$USER/run/data/armB_gen/calib/"
                            "calib_result.json")
    ap.add_argument("--out-dir", default="/data/home/$USER/run/eval")
    ap.add_argument("--validity-dir",
                    default="/data/home/$USER/run/data/baseline_sel/validity")
    ap.add_argument("--min-heavy-atoms", type=int, default=8)
    args = ap.parse_args()

    params, psrc = load_params(args.calib)
    models = args.models.split(",")
    seeds = args.seeds.split(",")
    table = {}
    for m in models:
        for s in seeds:
            path = os.path.join(args.base, m, "%s_panel.csv" % s)
            if not os.path.exists(path):
                print("[summary] MISSING %s/%s" % (m, s))
                continue
            rows, n_bad = load_panel(path)
            heavy = load_validity(os.path.join(
                args.validity_dir, "%s_%s_heavy.json" % (m, s)))
            if heavy is None:
                print("[summary] WARN no validity file for %s/%s -- gate off"
                      % (m, s))
            st = seed_stats(rows, params, heavy, args.min_heavy_atoms)
            st["n_bad_rows"] = n_bad
            mf = os.path.join(args.base, m, "%s_manifest.json" % s)
            if os.path.exists(mf):
                with open(mf) as f:
                    meta = json.load(f)
                st["n_selected"] = meta.get("n_selected")
                st["source"] = meta.get("ckpt_or_source", "")
            table.setdefault(m, {})[s] = st

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "baseline_sel_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "n_selected", "n_complete_panels",
                    "sel_scalar_mean", "sel_scalar_max", "sel_norm_FGFR1",
                    "sel_norm_FGFR3", "sel_norm_FGFR4", "score_FGFR2",
                    "score_FGFR1", "score_FGFR3", "score_FGFR4",
                    "n_bad_rows", "n_dropped_validity", "validity_gate"])
        for m in models:
            for s in seeds:
                st = table.get(m, {}).get(s)
                if not st:
                    w.writerow([m, s] + [""] * 14)
                    continue
                w.writerow([m, s, st.get("n_selected", ""), st["n_complete"],
                            fmt(st.get("sel_scalar_mean")),
                            fmt(st.get("sel_scalar_max_mean")),
                            fmt(st.get("sel_norm_FGFR1")),
                            fmt(st.get("sel_norm_FGFR3")),
                            fmt(st.get("sel_norm_FGFR4")),
                            fmt(st.get("score_FGFR2")),
                            fmt(st.get("score_FGFR1")),
                            fmt(st.get("score_FGFR3")),
                            fmt(st.get("score_FGFR4")),
                            st["n_bad_rows"], st["n_dropped_validity"],
                            int(st["validity_gate"])])
    # model-level mean +/- std across seeds
    agg = {}
    for m in models:
        sts = [table[m][s] for s in seeds if table.get(m, {}).get(s)
               and "sel_scalar_mean" in table[m][s]]
        if len(sts) < 2:
            agg[m] = None
            continue
        agg[m] = {}
        for key in (["sel_scalar_mean", "sel_scalar_max_mean"]
                    + ["sel_norm_%s" % X for X in OFF]
                    + ["score_%s" % F for F in FAMILIES]):
            vals = [st[key] for st in sts]
            agg[m][key] = (float(np.mean(vals)), float(np.std(vals)), vals)
        agg[m]["n_seeds"] = len(sts)
        agg[m]["n_dropped_validity"] = sum(st["n_dropped_validity"] for st in sts)

    md_path = os.path.join(args.out_dir, "baseline_sel_summary.md")
    with open(md_path, "w") as f:
        f.write("# P1c 基线四受体选择性面板汇总（论文主表原料）\n\n")
        f.write("- 生成：%s；驱动 `deploy/baseline_sel_dock.py`（协议=armC 冻结口径："
                "obabel gasteiger pdbqt → Vina dock ex=4 n_poses=5 → best pose → "
                "score → optimize；四盒硬编码；μ/σ=%s）\n"
                % (__import__("time").strftime("%Y-%m-%d %H:%M"), psrc))
        f.write("- 口径：每模型每种子 ≤3000 分子（口袋内均匀步进子采样，确定性）；"
                "完整四受体面板分子进入统计；**Sel_scalar 越低越偏 FGFR2**（冻结口径，"
                "负=偏 FGFR2；方向哨兵=lirafugratinib，共价来源仅作方向核对）；分子级有效性门=%d 重原子"
                "（超门分子剔除，见 deploy/ligand_validity.py）\n\n"
                % args.min_heavy_atoms)
        f.write("| 方法 | n(seed平均) | 门剔 | Sel_scalar mean | Sel_scalar max形 | Sel_norm FGFR1 | Sel_norm FGFR3 | Sel_norm FGFR4 | score FGFR2 | score FGFR1/3/4 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for m in models:
            a = agg.get(m)
            if not a:
                f.write("| %s | （在途） | — | — | — | — | — | — | — | — |\n"
                        % MODEL_LABEL.get(m, m))
                continue
            def ms(k, nd=3):
                mu, sd, _ = a[k]
                return "%s±%s" % (fmt(mu, nd), fmt(sd, nd))
            per = " / ".join(fmt(v) for v in a["sel_scalar_mean"][2])
            f.write("| %s | %d | %d | **%s** (%s) | %s | %s | %s | %s | %s | %s / %s / %s |\n"
                    % (MODEL_LABEL.get(m, m), a["n_seeds"],
                       a["n_dropped_validity"],
                       ms("sel_scalar_mean"), per,
                       ms("sel_scalar_max_mean"),
                       ms("sel_norm_FGFR1"), ms("sel_norm_FGFR3"),
                       ms("sel_norm_FGFR4"), ms("score_FGFR2"),
                       ms("score_FGFR1"), ms("score_FGFR3"),
                       ms("score_FGFR4")))
        f.write("\n## 逐种子明细\n\n")
        f.write("| 方法 | 种子 | 子采样 | 完整面板 | 门剔 | Sel_scalar | Sel_max | SN_F1 | SN_F3 | SN_F4 | sc_F2 | sc_F1 | sc_F3 | sc_F4 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for m in models:
            for s in seeds:
                st = table.get(m, {}).get(s)
                if not st or "sel_scalar_mean" not in st:
                    f.write("| %s | %s | — | — | — | — | — | — | — | — | — | — | — | — |\n"
                            % (MODEL_LABEL.get(m, m), s))
                    continue
                f.write("| %s | %s | %s | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n"
                        % (MODEL_LABEL.get(m, m), s, st.get("n_selected", "?"),
                           st["n_complete"], st["n_dropped_validity"],
                           fmt(st.get("sel_scalar_mean")),
                           fmt(st.get("sel_scalar_max_mean")),
                           fmt(st.get("sel_norm_FGFR1")),
                           fmt(st.get("sel_norm_FGFR3")),
                           fmt(st.get("sel_norm_FGFR4")),
                           fmt(st.get("score_FGFR2")),
                           fmt(st.get("score_FGFR1")),
                           fmt(st.get("score_FGFR3")),
                           fmt(st.get("score_FGFR4"))))
        f.write("\n## 口径脚注（沿 G2_master_table 口径传承）\n\n")
        f.write("0. **方向**：Sel_norm/Sel_scalar = z_FGFR2 − z_off（平均形）/ z_FGFR2 − "
                "max(z_off)（最大形），**越低（越负）越偏 FGFR2**；方向哨兵=lirafugratinib"
                "（实验 5616×；共价来源，仅方向核对）。v0.9 主表「越高越偏」表述系方向笔误，2026-09-11 勘误。\n")
        f.write("1. DiffSBDD 三 run=CrossDocked 年份子集（2021/22/23）非独立随机种子"
                "（G2 表 ‡ 传承）；其 mean±std 为跨年份离散。s2021 生成退化"
                "（22/41 口袋单原子输出，G2 有效率 19.3%%）：有效性门剔除 "
                "%d/%d 分子后统计（剩余来自健康口袋）。\n"
                % (table["diffsbdd"]["s2021"]["n_dropped_validity"],
                   table["diffsbdd"]["s2021"].get("n_selected", 0)))
        f.write("2. Pocket2Mol 为 10k iter 欠训适配版（G2 表 ‡‡ 传承）；本次面板子采样"
                "覆盖 49/53 口袋（4 口袋无 SDF 命中）。\n")
        f.write("3. MolCRAFT 分子源=G2 幸存 generated.pt（last.ckpt=epoch14，100/口袋，"
                "sample_steps=100，ref 原子数），30 口袋×100 子采样——与 G2 冻结数字同源；"
                "s2022 val_loss 最低 ckpt 为 epoch13（6.00）与所用 epoch14（6.02）差异已注记。\n")
        f.write("4. 各基线口袋集互不相同且 ≠ armC 口袋集（32 FGFR2 测试口袋）——主表"
                "六方对比须用非配对 Welch t + BH（审批件口径 3），不做配对检验。\n")
        f.write("5. FLOWR 96 口袋、MolCRAFT 30 口袋（MolCRAFT 自有 crossdocked 测试集"
                "前 30）、DiffSBDD 41-44 口袋——面板分子均 ≤3000/seed 红线内。\n")
    print("[summary] wrote %s and %s" % (csv_path, md_path))
    for m in models:
        a = agg.get(m)
        if a:
            print("[summary] %-10s Sel_scalar %s±%s (n_seeds=%d)"
                  % (m, fmt(a["sel_scalar_mean"][0]),
                     fmt(a["sel_scalar_mean"][1]), a["n_seeds"]))


if __name__ == "__main__":
    main()
