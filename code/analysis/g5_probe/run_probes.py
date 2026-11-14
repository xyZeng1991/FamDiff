# -*- coding: utf-8 -*-
"""G5 探针管线 · 主运行入口(T1/T2/T3 × {logistic, mlp} × 3 种子)。

用法(WSL 系统 python3):
  python3 run_probes.py --data-dir <输入目录> --out-dir <输出目录>
                        [--config config.json] [--tasks T1p,T2p,T3p|T1,T2,T3]
                        [--models logistic,mlp] [--B 10000] [--no-fig]
                        [--vectors-npy P] [--sidecar-csv P] [--descriptors-csv P]
                        [--split-dir D]

任务口径(修订5): T1p=R5-1 三分类 {other_rtk, non_rtk_kinase, non_kinase};
T2p/T3p=R5-2/R5-3, 方案层裁定前显式阻断(BlockedTaskError);
T1/T2/T3=方案 §5 原口径, 保留作预注册记录。判据常量与统计口径零改动(修订5 R5-5)。

默认输入布局(均可覆盖): data-dir 下 vectors.npy / vectors_meta.csv / descriptors.csv /
split_<seed>.csv; 真实冻结产物建议显式给 --vectors-npy/--sidecar-csv(vectors/ 只读)
与 --split-dir(data/g5/anno/)。split 主键兼容 protein_filename(实测
冻结 schema)与 pocket_idx; 侧列兼容 split/side。

输出(out-dir):
  results.json          全部读数 + 口径注记 + 溯源
  results_T{1,2,3}.csv  逐(种子,模型)读数
  fig_gap.png           主图 Δ = T1 - T2 ± 95%CI
  verdict_draft.json    仅按冻结常量机械落判, DRAFT, 供人工复核

红线执行: 仅用冻结 split(禁止重切); 同 UniProt/cluster 同侧硬断言;
弱容量模型; 标准化仅 fit train 侧; 无特征选择/调参。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loaders import (BlockedTaskError, DESCRIPTOR_COLS, T3PB_COLS, TaskDataset,
                     VECTOR_DIM, build_task_dataset, load_descriptors,
                     load_split, load_t2_labels, load_vectors, support_table)
from features import Standardizer
from models import make_probe
from metrics import (apply_verdict_constants, average_confusions,
                     balanced_acc_from_confusion, balanced_accuracy,
                     bootstrap_delta, bootstrap_seed, cluster_bootstrap,
                     confusion_counts, summarize_seeds)

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
D4_DEFAULT_MIN = 10


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions() -> Dict[str, str]:
    import sklearn
    out = {"python": platform.python_version(), "numpy": np.__version__,
           "scikit-learn": sklearn.__version__}
    try:
        import matplotlib
        out["matplotlib"] = matplotlib.__version__
    except Exception:
        out["matplotlib"] = "unavailable"
    return out



def fit_and_eval(ds: TaskDataset, model_name: str, cfg: dict, B: int,
                 no_fig: bool = False) -> dict:
    """单(种子, 任务, 模型): 标准化(train) -> 拟合 -> test balanced acc + CI。"""
    std = Standardizer().fit(ds.X_train)          # 红线: 仅 train 侧统计量
    Xtr, Xte = std.transform(ds.X_train), std.transform(ds.X_test)
    print(f"[fit] task={ds.task} model={model_name} seed={ds.seed} "
          f"X_train={Xtr.shape} X_test={Xte.shape} n_classes={ds.n_classes}",
          flush=True)
    probe = make_probe(model_name, n_in=Xtr.shape[1], n_classes=ds.n_classes,
                       seed=ds.seed, mlp_cfg=cfg["models"]["mlp"],
                       logistic_cfg=cfg["models"]["logistic"])
    t0 = time.time()
    probe.fit(Xtr, ds.y_train)
    fit_s = time.time() - t0
    pred = probe.predict(Xte)
    acc = balanced_accuracy(ds.y_test, pred, ds.n_classes)
    ci = cluster_bootstrap(ds.y_test, pred, ds.cluster_test, ds.n_classes,
                           B=B, level=0.95,
                           seed=bootstrap_seed(ds.seed, ds.task, model_name, "ci"))
    conf = confusion_counts(ds.y_test, pred, ds.n_classes)
    support = conf.sum(axis=1)
    recalls = {}
    for i, lab in enumerate(ds.labels):
        recalls[lab] = (float(conf[i, i] / support[i]) if support[i] > 0 else None)
    row = {"task": ds.task, "model": model_name, "seed": int(ds.seed),
           "labels": list(ds.labels),
           "n_train_pockets": int(len(ds.y_train)),
           "n_test_pockets": int(len(ds.y_test)),
           "n_test_clusters": int(len(set(ds.cluster_test.tolist()))),
           "n_test_uniprots": int(len(set(ds.uniprot_test.tolist()))),
           "acc": float(acc), "ci_low": float(ci["ci_low"]),
           "ci_high": float(ci["ci_high"]),
           "recalls_test": recalls,
           "confusion_test": conf.tolist(),
           "fit_seconds": round(float(fit_s), 3)}
    return row, pred



def d4_pairwise(ds: TaskDataset, model_name: str, cfg: dict, B: int,
                min_test_pockets: int) -> Optional[dict]:
    """冻结文档 §D4: 某 FGFR 亚型 test 支持 < min_test_pockets 时,
    追加 1v1 二分类(同探针协议, 门槛不变), 仅作补充证据。"""
    labels = list(ds.labels)
    low = [lab for i, lab in enumerate(labels)
           if int((ds.y_test == i).sum()) < min_test_pockets]
    if not low:
        return None
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            tr_m = np.isin(ds.y_train, [i, j])
            te_m = np.isin(ds.y_test, [i, j])
            if tr_m.sum() == 0 or te_m.sum() == 0:
                continue
            ytr = (ds.y_train[tr_m] == j).astype(np.int64)   # 局部 0/1
            yte = (ds.y_test[te_m] == j).astype(np.int64)
            std = Standardizer().fit(ds.X_train[tr_m])
            probe = make_probe(model_name, n_in=ds.X_train.shape[1], n_classes=2,
                               seed=ds.seed, mlp_cfg=cfg["models"]["mlp"],
                               logistic_cfg=cfg["models"]["logistic"])
            probe.fit(std.transform(ds.X_train[tr_m]), ytr)
            pred = probe.predict(std.transform(ds.X_test[te_m]))
            acc = balanced_accuracy(yte, pred, 2)
            ci = cluster_bootstrap(yte, pred, ds.cluster_test[te_m], 2, B=B,
                                   level=0.95,
                                   seed=bootstrap_seed(ds.seed, "pair", model_name, "ci"))
            pairs.append({"pair": f"{a}_vs_{b}", "seed": int(ds.seed),
                          "n_test_pockets": int(te_m.sum()),
                          "acc": float(acc), "ci_low": float(ci["ci_low"]),
                          "ci_high": float(ci["ci_high"]),
                          "random_level": 0.5})
    return {"triggered": True, "min_test_pockets_threshold": int(min_test_pockets),
            "low_support_classes": low, "pairs": pairs,
            "note": "补充证据(§D4); 判读仍用方案 §1 常量, 二分类随机水位 0.5, 门槛常量不变"}


def run_pipeline(data_dir: str, out_dir: str, config_path: str = DEFAULT_CONFIG,
                 tasks: Optional[List[str]] = None,
                 models: Optional[List[str]] = None,
                 B: Optional[int] = None,
                 make_fig: bool = True,
                 vectors_path: Optional[str] = None,
                 sidecar_path: Optional[str] = None,
                 descriptors_path: Optional[str] = None,
                 split_dir: Optional[str] = None,
                 t2_labels_path: Optional[str] = None,
                 vectors_t4_path: Optional[str] = None,
                 anno_csv: Optional[str] = None) -> dict:
    t_start = time.time()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    tasks = tasks or ["T1", "T2", "T3"]
    models = models or ["logistic", "mlp"]
    B = int(B) if B else int(cfg["metrics"]["bootstrap"]["B"])
    os.makedirs(out_dir, exist_ok=True)

    # 路径解析: 默认 data-dir 布局; 真实冻结产物用显式覆盖(只读消费, 不移动不复制)
    vectors_path = vectors_path or os.path.join(data_dir, "vectors.npy")
    sidecar_path = sidecar_path or os.path.join(data_dir, "vectors_meta.csv")
    desc_path = descriptors_path or os.path.join(data_dir, "descriptors.csv")
    split_dir = split_dir or data_dir

    # 实测: D2 sidecar 标注列全空, 需从冻结 anno_master.csv 按 slot 注入(R6/正式运行口径)
    anno_csv = anno_csv or os.path.join(split_dir, "anno_master.csv")
    X, meta, load_notes = load_vectors(vectors_path, sidecar_path,
                                       annotate_from=anno_csv)
    descriptors = None
    if os.path.exists(desc_path):
        # 修订6 R6-3: T2'' 不用 pid; 描述子列名按 D2 交付实测映射到规范名
        desc_column_map = {"volume_A3": "volume_05grid_A3",
                           "hydrophobic_sasa_A2": "sasa_C_A2",
                           "net_charge": "net_charge_e"}
        desc_required = (DESCRIPTOR_COLS if "T3" in tasks
                         else ("idx",) + T3PB_COLS)
        descriptors = load_descriptors(desc_path, required_cols=desc_required,
                                       column_map=desc_column_map)
    elif "T3" in tasks:
        raise FileNotFoundError(f"T3 在任务清单中但缺少 descriptors.csv: {desc_path}")

    # 修订6 R6-1: T2'' 标签表(交付前 BlockedTaskError; 已冻结文件可直接消费)
    t2_labels = None
    t2_labels_resolved = None
    if any(t in ("T2pb", "T3pb") for t in tasks):
        cands = ([t2_labels_path] if t2_labels_path else []) + [
            os.path.join(split_dir, "t2_labels.csv"),
            os.path.join(data_dir, "t2_labels.csv")]
        t2_labels_resolved = next((p for p in cands if p and os.path.exists(p)), None)
        if t2_labels_resolved is None:
            raise BlockedTaskError(
                "T2pb/T3pb 等待数据侧交付 t2_labels.csv(修订6 R6-1); 已查找: "
                + ", ".join(str(c) for c in cands))
        t2_labels = load_t2_labels(t2_labels_resolved)

    # 修订6 R6-4: T4 全原子向量(挂 T1' 类, 特征换 vectors_t4.npy)
    vectors_t4_path = vectors_t4_path or os.path.join(data_dir, "vectors_t4.npy")
    X_t4 = None
    # 向量实际维度(G5=256 / G5b P2M=512): 防错接断言以实际维度为准
    expected_vec_dim = int(X.shape[1])
    if "T4" in tasks:
        if not os.path.exists(vectors_t4_path):
            raise FileNotFoundError(
                f"T4 在任务清单中但缺少全原子向量: {vectors_t4_path}"
                f"(修订6 R6-4; D2 产出 vectors_t4.npy)")
        X_t4 = np.load(vectors_t4_path)
        if X_t4.ndim != 2 or X_t4.shape[1] != expected_vec_dim or X_t4.shape[0] != len(meta):
            raise ValueError(
                f"vectors_t4 形状不符: {X_t4.shape}, 期望 ({len(meta)}, {expected_vec_dim})"
                f"(须与主向量同维)")
        X_t4 = np.ascontiguousarray(X_t4.astype(np.float32))

    input_files = {}
    for tag, p in (("vectors.npy", vectors_path), ("sidecar", sidecar_path),
                   ("descriptors.csv", desc_path)):
        if os.path.exists(p):
            input_files[tag] = {"path": os.path.abspath(p),
                                "sha256": sha256_file(p),
                                "bytes": int(os.path.getsize(p))}
    for s in seeds:
        p = os.path.join(split_dir, f"split_{s}.csv")
        if os.path.exists(p):
            input_files[f"split_{s}.csv"] = {"path": os.path.abspath(p),
                                             "sha256": sha256_file(p),
                                             "bytes": int(os.path.getsize(p))}
    if t2_labels_resolved:
        input_files["t2_labels.csv"] = {"path": os.path.abspath(t2_labels_resolved),
                                        "sha256": sha256_file(t2_labels_resolved),
                                        "bytes": int(os.path.getsize(t2_labels_resolved))}
    if X_t4 is not None:
        input_files["vectors_t4.npy"] = {"path": os.path.abspath(vectors_t4_path),
                                         "sha256": sha256_file(vectors_t4_path),
                                         "bytes": int(os.path.getsize(vectors_t4_path))}
    if os.path.exists(anno_csv):
        input_files["anno_master.csv"] = {"path": os.path.abspath(anno_csv),
                                          "sha256": sha256_file(anno_csv),
                                          "bytes": int(os.path.getsize(anno_csv))}

    results: Dict[str, dict] = {t: {} for t in tasks}
    per_task_rows: Dict[str, List[dict]] = {t: [] for t in tasks}
    confusions: Dict[str, Dict[str, List]] = {t: {m: [] for m in models} for t in tasks}
    supports: Dict[str, dict] = {}
    exclusions: Dict[str, dict] = {}
    d4_results: Dict[str, dict] = {}
    # (task, model, seed) -> (y_test, pred, cluster_test, n_classes): Δ 复用, 免重训
    preds_cache: Dict[tuple, tuple] = {}

    for seed in seeds:
        split = load_split(os.path.join(split_dir, f"split_{seed}.csv"))
        for task in tasks:
            X_used = X_t4 if task == "T4" else X
            ds = build_task_dataset(task, X_used, meta, split, descriptors, seed,
                                    t2_labels=t2_labels,
                                    expected_vec_dim=expected_vec_dim)
            supports.setdefault(task, {})[str(seed)] = support_table(ds)
            if ds.excluded:
                exclusions.setdefault(task, {}).setdefault(str(seed), ds.excluded)
            for model_name in models:
                r, pred = fit_and_eval(ds, model_name, cfg, B)
                per_task_rows[task].append(r)
                preds_cache[(task, model_name, seed)] = (
                    np.asarray(ds.y_test, dtype=np.int64).copy(),
                    np.asarray(pred, dtype=np.int64).copy(),
                    np.asarray(ds.cluster_test, dtype=object).copy(),
                    int(ds.n_classes))
                confusions[task][model_name].append(np.asarray(r["confusion_test"], dtype=np.float64))
                # §D4 兜底: FGFR 亚型任务(T2/T3)与修订5 的 T2p/T3p(R5-3 原样适用);
                # T1/T1p 是分组任务, 不适用
                if task in ("T2", "T3", "T2p", "T3p"):
                    d4 = d4_pairwise(ds, model_name, cfg, B,
                                     int(cfg.get("d4_power_fallback", {})
                                         .get("min_test_support_pockets", D4_DEFAULT_MIN)))
                    if d4:
                        d4_results.setdefault(task, {}).setdefault(model_name, []).append(d4)

    # ---- 聚合 + Delta + 判定 --------------------------------------------
    min_support_seen: Dict[str, int] = {}
    for task in tasks:
        if not per_task_rows[task]:
            continue
        results[task] = {}
        rows = per_task_rows[task]
        for model_name in models:
            mrows = [r for r in rows if r["model"] == model_name]
            if not mrows:
                continue
            summ = summarize_seeds(mrows)
            summ["per_seed"] = mrows
            summ["confusion_avg"] = average_confusions(confusions[task][model_name])
            results[task][model_name] = summ
        # per-class test 支持跨种子最小值(用于 D4 说明)
        label_list = rows[0]["labels"]
        ms = {}
        for lab in label_list:
            vals = []
            for r in rows:
                i = r["labels"].index(lab)
                vals.append(int(np.asarray(r["confusion_test"])[i].sum()))
            ms[lab] = int(min(vals))
        min_support_seen[task] = min(ms.values()) if ms else 10 ** 9

    delta = {}
    t1_key = next((k for k in ("T1p", "T1") if k in tasks), "T1")
    t2_key = next((k for k in ("T2pb", "T2p", "T2") if k in tasks), "T2")
    t2_block = "t2p" if t2_key == "T2pb" else None
    if t1_key in results and t2_key in results:
        for model_name in models:
            if not (results.get(t1_key, {}).get(model_name) and results.get(t2_key, {}).get(model_name)):
                continue
            r1 = {r["seed"]: r for r in per_task_rows[t1_key] if r["model"] == model_name}
            r2 = {r["seed"]: r for r in per_task_rows[t2_key] if r["model"] == model_name}
            per_seed = []
            for seed in seeds:
                a1, a2 = r1[seed], r2[seed]
                per_seed.append({"seed": int(seed),
                                 "delta_point": float(a1["acc"] - a2["acc"])})
            # 每种子 Δ CI: T1/T2 独立 bootstrap(口径注记); 复用主循环预测, 不重训
            delta_ci_per_seed = []
            for seed in seeds:
                y1, p1, c1, k1 = preds_cache[(t1_key, model_name, seed)]
                y2, p2, c2, k2 = preds_cache[(t2_key, model_name, seed)]
                dci = bootstrap_delta(y1, p1, c1, y2, p2, c2,
                                      n_classes_t1=k1, n_classes_t2=k2, B=B,
                                      seed_t1=bootstrap_seed(seed, t1_key, model_name, "delta_t1"),
                                      seed_t2=bootstrap_seed(seed, t2_key, model_name, "delta_t2"))
                delta_ci_per_seed.append(dci)
            lo = np.mean([d["ci_low"] for d in delta_ci_per_seed])
            hi = np.mean([d["ci_high"] for d in delta_ci_per_seed])
            pts = [d["delta_point"] for d in per_seed]
            delta[model_name] = {"delta_mean": float(np.mean(pts)),
                                 "delta_std": float(np.std(pts)),
                                 "ci_low_mean": float(lo), "ci_high_mean": float(hi),
                                 "per_seed": per_seed, "per_seed_ci": delta_ci_per_seed,
                                 "expected_pp": float(cfg["criteria"]["delta_expected_pp"]),
                                 "caliber_note": cfg["metrics"]["delta"]["caliber_note"]}

    # T4(修订6 R6-4, 挂 T1' 类): Δt4 = acc(全原子) − acc(512 截断), 独立 bootstrap 口径同 Δ
    delta_t4 = {}
    if "T4" in results and t1_key in results:
        for model_name in models:
            if not (results.get("T4", {}).get(model_name) and results.get(t1_key, {}).get(model_name)):
                continue
            per_seed4, per_seed_ci4 = [], []
            for seed in seeds:
                a4 = next(r for r in per_task_rows["T4"]
                          if r["model"] == model_name and r["seed"] == seed)
                a1 = next(r for r in per_task_rows[t1_key]
                          if r["model"] == model_name and r["seed"] == seed)
                per_seed4.append({"seed": int(seed),
                                  "delta_point": float(a4["acc"] - a1["acc"])})
                y4, p4, c4, k4 = preds_cache[("T4", model_name, seed)]
                y1, p1, c1, k1 = preds_cache[(t1_key, model_name, seed)]
                dci = bootstrap_delta(y4, p4, c4, y1, p1, c1,
                                      n_classes_t1=k4, n_classes_t2=k1, B=B,
                                      seed_t1=bootstrap_seed(seed, "T4", model_name, "delta_t1"),
                                      seed_t2=bootstrap_seed(seed, t1_key, model_name, "delta_t2"))
                per_seed_ci4.append(dci)
            lo4 = float(np.mean([d["ci_low"] for d in per_seed_ci4]))
            hi4 = float(np.mean([d["ci_high"] for d in per_seed_ci4]))
            pts4 = [d["delta_point"] for d in per_seed4]
            delta_t4[model_name] = {
                "delta_mean": float(np.mean(pts4)), "delta_std": float(np.std(pts4)),
                "ci_low_mean": lo4, "ci_high_mean": hi4,
                "per_seed": per_seed4, "per_seed_ci": per_seed_ci4,
                "note": "Δt4 = acc(全原子 T4) − acc(512 截断); 负值 = 截断信息损失; "
                        "T1/T2 各自独立 bootstrap 非配对(口径同 Δ, 修订6 R6-4 挂 T1' 类)"}

    # ---- 判定(仅按常量机械; DRAFT) --------------------------------------
    crit = cfg["criteria"]
    verdict_models = {}
    t1_summary, t2_summary = {}, {}
    for model_name in models:
        t1s = results.get(t1_key, {}).get(model_name)
        t2s = results.get(t2_key, {}).get(model_name)
        if not (t1s and t2s):
            continue
        v = apply_verdict_constants(t1s["acc_mean"], t2s["ci_low_mean"],
                                    t2s["ci_high_mean"], crit,
                                    block=t2_block, task_label=t2_key)
        verdict_models[model_name] = v
        t1_summary[model_name] = {"acc_mean": t1s["acc_mean"], "acc_std": t1s["acc_std"]}
        t2_summary[model_name] = {"ci_low_mean": t2s["ci_low_mean"],
                                  "ci_high_mean": t2s["ci_high_mean"],
                                  "acc_mean": t2s["acc_mean"]}
    overall = None
    if verdict_models:
        vals = {v["verdict"] for v in verdict_models.values()}
        overall = (vals.pop() if len(vals) == 1 else "divergent_across_models")
    verdict = {"DRAFT": True,
               "overall": overall,
               "per_model": verdict_models,
               "t1_summary": t1_summary,
               "t2_summary": t2_summary,
               "t3_note": ("T3/T3p 为归因对照(方案 §5 / 修订5 R5-3), 不参与 §1 判定门槛; "
                           "T3 可分/不可分的叙事含义见方案 §6 情形A分支。"),
               "revision_note": ("修订5 口径: T1p={other_rtk, non_rtk_kinase, non_kinase}(R5-1); "
                                 "T2p/T3p=非FGFR RTK 家族判别, R5-2 机械执行严格口径 0/4 HALT, "
                                 "等方案层裁定; R5-4: FGFR 亚型结构性不可评估(654 实例单 cluster, "
                                 "FGFR3 零实例, FGFR4 n=7), 仅作结论记录独立条目, "
                                 "禁止表述为『表示层面判别失败』。"),
               "revision_note_r6": ("修订6(第二轮定稿裁定): T2''=二分类{TK, ST_KINASE}(R6-1, "
                                    "标签表 t2_labels.csv 已冻结消费, EXCLUDED 实例按表排除); "
                                    "门槛=盲区 CI上界<0.55 / 可分 CI下界>0.65(R6-2, 先于真实运行预注册); "
                                    "T3''=3 维理化描述子, pid 不用(R6-3); T4 挂 T1' 类(R6-4); "
                                    "三层坍缩=数据层结论, 仅作结论记录数据层条目, 不作表示层结论引用(R6-5)。"),
               "task_keys": {"t1": t1_key, "t2": t2_key,
                             "criteria_block": t2_block or "t2_default"},
               "delta_expected_note": ("Δ=T1−T2 预期 >40pp(方案 §1), 仅为预期, 非判定门槛。"),
               "disclaimer": "DRAFT 判定仅按冻结常量机械落判, 仅供人工复核, 非最终判定。"}

    caliber_notes = [
        "balanced accuracy = macro recall, 仅计 test 侧有支持的类(bootstrap 重采样丢类时同样剔除)",
        f"95%CI = cluster 级 bootstrap(B={B}, test cluster 有放回, percentile)",
        f"Δ CI 口径: {t1_key}/{t2_key} 各自 test 集独立 bootstrap, 非配对(冻结文档 §D3)",
        "3 种子 CI 汇总口径: CI 端点取 3 种子均值, 同时报告 min/max 包络(results.json)",
        "MLP weight_decay=L2 并入梯度(torch optim.Adam 语义); MLP 无类权重(规格未规定, 实现层注记)",
        "bootstrap 随机性: 每个读数的种子由 (split种子,任务,模型,用途) 确定性派生, 完全可复现",
        f"D4 触发: 任一种子某 FGFR 亚型 test 口袋支持 < "
        f"{int(cfg.get('d4_power_fallback', {}).get('min_test_support_pockets', D4_DEFAULT_MIN))} "
        f"即对该任务跑 1v1 补充(门槛不变)",
    ]
    if t2_key == "T2pb":
        caliber_notes.append(
            "T2'' 门槛=修订6 R6-2(第二轮定稿裁定, 先于真实运行预注册): "
            "盲区 CI上界<0.55 / 可分 CI下界>0.65, 随机水位 0.5; "
            "标签表 t2_labels.csv 中 EXCLUDED 实例按冻结口径排除")

    out = {"meta": {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_seconds": round(time.time() - t_start, 1),
        "versions": versions(),
        "config_path": os.path.abspath(config_path),
        "config_sha256": sha256_file(config_path),
        "data_dir": os.path.abspath(data_dir),
        "resolved_paths": {"vectors": os.path.abspath(vectors_path),
                           "sidecar": os.path.abspath(sidecar_path),
                           "descriptors": os.path.abspath(desc_path),
                           "split_dir": os.path.abspath(split_dir),
                           "anno_csv": os.path.abspath(anno_csv)},
        "sidecar_annotation": load_notes,
        "input_files": input_files,
        "seeds": seeds,
        "B": B,
        "tasks_run": tasks,
        "models_run": models,
        "caliber_notes": caliber_notes,
    },
        "exclusions": exclusions,
        "supports": supports,
        "min_test_support_pockets": min_support_seen,
        "tasks": results,
        "delta": delta,
        "delta_t4": delta_t4 or None,
        "d4_pairwise_supplement": d4_results or None,
    }

    # ---- 落盘 ------------------------------------------------------------
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for task in tasks:
        rows = per_task_rows[task]
        if not rows:
            continue
        _write_csv(os.path.join(out_dir, f"results_{task}.csv"), rows)
    with open(os.path.join(out_dir, "verdict_draft.json"), "w", encoding="utf-8") as f:
        json.dump(verdict, f, ensure_ascii=False, indent=2)
    if make_fig:
        try:
            _make_fig(out, os.path.join(out_dir, "fig_gap.png"))
        except Exception as e:  # 图失败不阻塞读数交付, 但留痕
            out["meta"]["fig_error"] = str(e)
            with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
    return out



def _write_csv(path: str, rows: List[dict]) -> None:
    import csv
    base = ["task", "model", "seed", "n_train_pockets", "n_test_pockets",
            "n_test_clusters", "n_test_uniprots", "acc", "ci_low", "ci_high", "fit_seconds"]
    # 各 seed 的标签集可能不同(某类整侧缺失), 取并集并保持出现顺序
    label: List[str] = []
    for r in rows:
        for lab in r["labels"]:
            if lab not in label:
                label.append(lab)
    recall_cols = [f"recall_{lab}" for lab in label]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(base + recall_cols + ["labels"])
        for r in rows:
            w.writerow([r[c] for c in base] +
                       [r["recalls_test"].get(lab) for lab in label] +
                       ["|".join(r["labels"])])



def _cjk_font_name():
    """探测可用 CJK 字体; 无则返回 None(图内文字回退英文)。"""
    try:
        from matplotlib import font_manager
        keys = ("Noto Sans CJK", "Noto Serif CJK", "WenQuanYi", "SimHei",
                "Source Han", "AR PL UMing", "AR PL New Sung", "Microsoft YaHei")
        for f in font_manager.fontManager.ttflist:
            for k in keys:
                if k in f.name:
                    return f.name
    except Exception:
        pass
    return None



def _make_fig(results: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    tasks_d = results.get("tasks", {})
    t1k = "T1p" if "T1p" in tasks_d else "T1"
    t2k = next((k for k in ("T2pb", "T2p", "T2") if k in tasks_d), None)
    if t2k is None:
        return
    r6 = (t2k == "T2pb")
    blind_v, caseb_v = (0.55, 0.65) if r6 else (0.35, 0.60)
    cjk = _cjk_font_name()
    if cjk:
        matplotlib.rcParams["font.family"] = [cjk, "DejaVu Sans"]
        t1_name = "T1' acc(R5-1 三类)" if t1k == "T1p" else "T1 acc(跨家族 3 类)"
        t2_name = ("T2'' acc(TK vs ST_KINASE)" if r6 else
                   ("T2' acc(四家族)" if t2k == "T2p" else "T2 acc(家族内 4 类)"))
        T1_LBL, T2_LBL, DL_LBL = t1_name, t2_name, f"Δ = {t1k} − {t2k}"
        L_T1, L_BLIND, L_CASEB = ("T1 门槛 0.80",
                                  f"盲区上界 {blind_v}" + ("(R6-2)" if r6 else ""),
                                  f"情形B 下界 {caseb_v}" + ("(R6-2)" if r6 else ""))
        YLAB = "balanced accuracy / Δ"
        TITLE = f"G5 判别性缺口 Δ = {t1k} − {t2k}(DRAFT, 判定仅供人工复核)"
    else:  # 无 CJK 字体的环境: 回退英文, 保证 fig_gap.png 不出豆腐块
        t1_name = "T1p acc (R5-1 3-class)" if t1k == "T1p" else "T1 acc (3-class)"
        t2_name = ("T2pb acc (TK vs ST_KINASE)" if r6 else
                   ("T2p acc (4-family)" if t2k == "T2p" else "T2 acc (4-class)"))
        T1_LBL, T2_LBL, DL_LBL = t1_name, t2_name, f"Delta = {t1k} - {t2k}"
        L_T1, L_BLIND, L_CASEB = ("T1 gate 0.80",
                                  f"blind upper {blind_v}" + (" (R6-2)" if r6 else ""),
                                  f"case-B lower {caseb_v}" + (" (R6-2)" if r6 else ""))
        YLAB = "balanced accuracy / delta"
        TITLE = f"G5 discriminative gap Delta = {t1k} - {t2k} (DRAFT, for coordinator review)"

    models = [m for m in ("logistic", "mlp")
              if tasks_d.get(t1k, {}).get(m) and tasks_d.get(t2k, {}).get(m)]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    width = 0.25
    xs = np.arange(len(models))
    crit = {"t1": 0.80, "blind": blind_v, "caseb": caseb_v}
    for k, (metric, color, label) in enumerate([
            (t1k, "#3b6db4", T1_LBL),
            (t2k, "#c2504c", T2_LBL),
            ("Δ", "#4f9d69", DL_LBL)]):
        means, errs_lo, errs_hi = [], [], []
        for m in models:
            if metric == t1k:
                s = tasks_d[t1k][m]
                mean, lo, hi = s["acc_mean"], s["ci_low_mean"], s["ci_high_mean"]
            elif metric == t2k:
                s = tasks_d[t2k][m]
                mean, lo, hi = s["acc_mean"], s["ci_low_mean"], s["ci_high_mean"]
            else:
                d = results["delta"][m]
                mean, lo, hi = d["delta_mean"], d["ci_low_mean"], d["ci_high_mean"]
            means.append(mean)
            errs_lo.append(max(mean - lo, 0.0))
            errs_hi.append(max(hi - mean, 0.0))
        pos = xs + (k - 1) * width
        ax.bar(pos, means, width=width * 0.92, color=color, alpha=0.85, label=label)
        ax.errorbar(pos, means, yerr=[errs_lo, errs_hi], fmt="none",
                    ecolor="#333333", elinewidth=1.2, capsize=4)
    for y, txt, ls in ((crit["t1"], L_T1, ":"),
                       (crit["blind"], L_BLIND, "--"),
                       (crit["caseb"], L_CASEB, "--")):
        ax.axhline(y, color="#888888", linestyle=ls, linewidth=1)
        ax.text(len(models) - 0.48, y + 0.008, txt, fontsize=7.5, color="#666666")
    ax.set_xticks(xs)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(YLAB)
    ax.set_title(TITLE, fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)



def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="G5 探针管线(冻结协议实现)")
    ap.add_argument("--data-dir", required=True,
                    help="默认输入目录布局的基目录(可被下列覆盖参数替代)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--tasks", default="T1,T2,T3",
                    help="逗号分隔: T1,T2,T3(原口径) 或 T1p,T2p,T3p(修订5 口径)")
    ap.add_argument("--models", default="logistic,mlp")
    ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--vectors-npy", default=None,
                    help="向量文件显式路径(如 vectors/vectors_main.npy, 只读)")
    ap.add_argument("--sidecar-csv", default=None,
                    help="旁列显式路径(如 vectors/sidecar.csv 或冻结 anno_master.csv, 只读)")
    ap.add_argument("--descriptors-csv", default=None,
                    help="描述子显式路径(T3 原口径 descriptors.csv; T3p 待裁定)")
    ap.add_argument("--split-dir", default=None,
                    help="split_<seed>.csv 所在目录(如冻结的 data/g5/anno/)")
    ap.add_argument("--t2-labels-csv", default=None,
                    help="T2'' 标签表路径(修订6 R6-1; 默认在 split-dir/data-dir 下找 t2_labels.csv)")
    ap.add_argument("--vectors-t4-npy", default=None,
                    help="全原子向量路径(修订6 R6-4 T4; D2 产出 vectors_t4.npy)")
    ap.add_argument("--anno-csv", default=None,
                    help="冻结 anno_master.csv(实测 D2 sidecar 标注列全空时按 slot 注入标注)")
    a = ap.parse_args(argv)
    canon = {"t1": "T1", "t2": "T2", "t3": "T3",
             "t1p": "T1p", "t2p": "T2p", "t3p": "T3p",
             "t2pb": "T2pb", "t3pb": "T3pb", "t4": "T4"}
    tasks = [canon[t.strip().lower()] for t in a.tasks.split(",") if t.strip()]
    run_pipeline(data_dir=a.data_dir, out_dir=a.out_dir, config_path=a.config,
                 tasks=tasks,
                 models=[m.strip() for m in a.models.split(",") if m.strip()],
                 B=a.B, make_fig=not a.no_fig,
                 vectors_path=a.vectors_npy, sidecar_path=a.sidecar_csv,
                 descriptors_path=a.descriptors_csv, split_dir=a.split_dir,
                 t2_labels_path=a.t2_labels_csv, vectors_t4_path=a.vectors_t4_npy,
                 anno_csv=a.anno_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
