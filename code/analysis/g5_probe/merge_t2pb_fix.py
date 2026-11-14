# -*- coding: utf-8 -*-
"""T2pb 特征错接修复后的合并脚本(2026-09-22)。

职责:
  1) 备份主 results.json -> results.json.pre_t2pb_fix.json;
  2) 确定性重建 T1p 预测并与已存读数逐位断言(保证 T1p/T4 原结果零改动);
  3) 用重跑产物(rerun_T2pb_T3pb/results.json)替换 tasks.T2pb/T3pb 及其 supports/
     exclusions/d4, 重算 Δ'=T1p−T2pb(口径与 run_probes 完全一致);
  4) 按 R6-2 块机械重算 verdict(T1p × T2pb);
  5) 重生成 fig_gap.png; 写 results.json 与 verdict_draft.json。
任一断言失败即中止, 不写任何文件。
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loaders import (BlockedTaskError, VECTOR_DIM, build_task_dataset,
                     load_descriptors, load_split, load_t2_labels, load_vectors)
from features import Standardizer
from models import make_probe
from metrics import (apply_verdict_constants, balanced_accuracy,
                     bootstrap_delta, bootstrap_seed)

BASE = "data/g5"
ANNO = os.path.join(BASE, "anno")
VM = "vectors/vectors_main.npy"
SIDECAR = "vectors/sidecar.csv"
VT4 = "vectors/vectors_t4.npy"
DESC = "vectors/descriptors.csv"
MAIN_OUT = "data/g5/probe_results"
RERUN_OUT = os.path.join(MAIN_OUT, "rerun_T2pb_T3pb")
SEEDS = [20260921, 20260922, 20260923]
MODELS = ["logistic", "mlp"]
DESC_MAP = {"volume_A3": "volume_05grid_A3",
            "hydrophobic_sasa_A2": "sasa_C_A2",
            "net_charge": "net_charge_e"}



def rebuild_dataset(task, X, meta, split, descriptors, seed, t2_labels):
    return build_task_dataset(task, X, meta, split, descriptors, seed,
                              t2_labels=t2_labels)


def fit_predict(ds, model_name, cfg):
    std = Standardizer().fit(ds.X_train)
    probe = make_probe(model_name, n_in=ds.X_train.shape[1],
                       n_classes=ds.n_classes, seed=ds.seed,
                       mlp_cfg=cfg["models"]["mlp"],
                       logistic_cfg=cfg["models"]["logistic"])
    probe.fit(std.transform(ds.X_train), ds.y_train)
    pred = probe.predict(std.transform(ds.X_test))
    acc = balanced_accuracy(ds.y_test, pred, ds.n_classes)
    return pred, float(acc)


def main() -> int:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(MAIN_OUT, "results.json"), encoding="utf-8") as f:
        main_res = json.load(f)
    with open(os.path.join(RERUN_OUT, "results.json"), encoding="utf-8") as f:
        rerun = json.load(f)

    # 1) 备份
    backup = os.path.join(MAIN_OUT, "results.json.pre_t2pb_fix.json")
    shutil.copy2(os.path.join(MAIN_OUT, "results.json"), backup)
    print(f"[backup] {backup}")

    # 2) 装载真实数据(与正式运行同一 loader 流程)
    X, meta, load_notes = load_vectors(VM, SIDECAR, annotate_from=ANNO and os.path.join(ANNO, "anno_master.csv"))
    X_t4 = None
    descriptors = load_descriptors(DESC,
                                   required_cols=("idx",) + tuple(
                                       ("volume_A3", "hydrophobic_sasa_A2", "net_charge")),
                                   column_map=DESC_MAP)
    t2_labels = load_t2_labels(os.path.join(ANNO, "t2_labels.csv"))

    # 3) T1p 确定性重建 + 逐位断言(不改 T1p 结果, 仅重建预测用于 Δ')
    t1_stored = main_res["tasks"]["T1p"]
    t2_new = rerun["tasks"]["T2pb"]
    t3_new = rerun["tasks"]["T3pb"]
    preds = {}
    for seed in SEEDS:
        split = load_split(os.path.join(ANNO, f"split_{seed}.csv"))
        ds1 = rebuild_dataset("T1p", X, meta, split, descriptors, seed, t2_labels)
        ds2 = rebuild_dataset("T2pb", X, meta, split, descriptors, seed,
                              t2_labels=t2_labels)
        for model_name in MODELS:
            p1, a1 = fit_predict(ds1, model_name, cfg)
            stored1 = next(r for r in t1_stored[model_name]["per_seed"]
                           if r["seed"] == seed)
            assert a1 == stored1["acc"], (
                f"T1p 重建读数与已存不一致 seed={seed} {model_name}: "
                f"{a1} != {stored1['acc']} —— 中止, 不写任何文件")
            p2, a2 = fit_predict(ds2, model_name, cfg)
            stored2 = next(r for r in t2_new[model_name]["per_seed"]
                           if r["seed"] == seed)
            assert a2 == stored2["acc"], (
                f"T2pb 重跑读数不一致 seed={seed} {model_name}")
            preds[("T1p", model_name, seed)] = (ds1.y_test.copy(), p1.copy(),
                                                ds1.cluster_test.copy(), ds1.n_classes)
            preds[("T2pb", model_name, seed)] = (ds2.y_test.copy(), p2.copy(),
                                                 ds2.cluster_test.copy(), ds2.n_classes)
    print("[assert] T1p 重建逐位一致; T2pb 重跑读数一致 —— 通过")

    # 4) Δ' = T1p − T2pb 重算(独立 bootstrap, 口径同 run_probes)
    B = int(cfg["metrics"]["bootstrap"]["B"])
    delta = {}
    for model_name in MODELS:
        per_seed, per_seed_ci = [], []
        for seed in SEEDS:
            y1, p1, c1, k1 = preds[("T1p", model_name, seed)]
            y2, p2, c2, k2 = preds[("T2pb", model_name, seed)]
            a1 = next(r for r in t1_stored[model_name]["per_seed"]
                      if r["seed"] == seed)["acc"]
            a2 = next(r for r in t2_new[model_name]["per_seed"]
                      if r["seed"] == seed)["acc"]
            per_seed.append({"seed": int(seed),
                             "delta_point": float(a1 - a2)})
            dci = bootstrap_delta(y1, p1, c1, y2, p2, c2,
                                  n_classes_t1=k1, n_classes_t2=k2, B=B,
                                  seed_t1=bootstrap_seed(seed, "T1p", model_name, "delta_t1"),
                                  seed_t2=bootstrap_seed(seed, "T2pb", model_name, "delta_t2"))
            per_seed_ci.append(dci)
        lo = float(np.mean([d["ci_low"] for d in per_seed_ci]))
        hi = float(np.mean([d["ci_high"] for d in per_seed_ci]))
        pts = [d["delta_point"] for d in per_seed]
        delta[model_name] = {"delta_mean": float(np.mean(pts)),
                             "delta_std": float(np.std(pts)),
                             "ci_low_mean": lo, "ci_high_mean": hi,
                             "per_seed": per_seed, "per_seed_ci": per_seed_ci,
                             "expected_pp": float(cfg["criteria"]["delta_expected_pp"]),
                             "caliber_note": cfg["metrics"]["delta"]["caliber_note"]}
        print(f"[delta] {model_name}: mean={delta[model_name]['delta_mean']:.4f} "
              f"CI=[{lo:.4f},{hi:.4f}]")

    # 5) verdict 重算(T1p × T2pb, R6-2 块)
    crit = cfg["criteria"]
    verdict_models = {}
    for model_name in MODELS:
        t1s = main_res["tasks"]["T1p"][model_name]
        t2s = t2_new[model_name]
        v = apply_verdict_constants(t1s["acc_mean"], t2s["ci_low_mean"],
                                    t2s["ci_high_mean"], crit,
                                    block="t2p", task_label="T2pb")
        verdict_models[model_name] = v
    vals = {v["verdict"] for v in verdict_models.values()}
    overall = vals.pop() if len(vals) == 1 else "divergent_across_models"
    verdict = main_res.get("verdict_draft") or {}
    verdict.update({"overall": overall, "per_model": verdict_models,
                    "task_keys": {"t1": "T1p", "t2": "T2pb",
                                  "criteria_block": "t2p"},
                    "rerun_note": ("2026-09-22 T2pb 特征错接修复后重算: 仅 tasks.T2pb/T3pb、"
                                   "delta、verdict、d4(T2pb/T3pb) 更新; T1p/T4 原读数逐位未动"
                                   "(T1p 预测确定性重建并断言一致)。")})

    # 6) 更新主 results 字段
    for key in ("T2pb", "T3pb"):
        main_res["tasks"][key] = rerun["tasks"][key]
    main_res["delta"] = delta
    main_res["d4_pairwise_supplement"] = rerun.get("d4_pairwise_supplement")
    for key in ("supports", "exclusions", "min_test_support_pockets"):
        src = rerun.get(key) or {}
        for task in ("T2pb", "T3pb"):
            if task in src:
                main_res.setdefault(key, {})
                if isinstance(main_res[key], dict):
                    main_res[key][task] = src[task]
    main_res["meta"]["rerun_patch"] = {
        "root_cause": ("build_task_dataset.feature_matrix 分发条件漏 T2pb, "
                       "T2pb 被描述子分支接管(3 维); T3pb 同特征同标签故逐位相同"),
        "fix": ("feature_matrix 补 T2pb→向量分支; build_task_dataset 出口加特征维度硬断言"
                "(T2pb=256/T3pb=3); fit 日志打印特征 shape"),
        "rerun_dir": RERUN_OUT,
        "t1p_t4_untouched": True,
        "t1p_reconstruction": "确定性重建预测并逐位断言 == 已存读数",
    }
    main_res["meta"]["sidecar_annotation"] = load_notes

    with open(os.path.join(MAIN_OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=2)
    with open(os.path.join(MAIN_OUT, "verdict_draft.json"), "w", encoding="utf-8") as f:
        json.dump(verdict, f, ensure_ascii=False, indent=2)

    # 7) fig 重生成
    import run_probes
    run_probes._make_fig(main_res, os.path.join(MAIN_OUT, "fig_gap.png"))
    print("[fig] fig_gap.png regenerated")

    # 更新 per-task csv(T2pb/T3pb)
    for task in ("T2pb", "T3pb"):
        rows = rerun["tasks"][task]
        all_rows = rows["logistic"]["per_seed"] + rows["mlp"]["per_seed"]
        run_probes._write_csv(os.path.join(MAIN_OUT, f"results_{task}.csv"), all_rows)
    print("[csv] results_T2pb.csv / results_T3pb.csv updated")
    print("MERGE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
