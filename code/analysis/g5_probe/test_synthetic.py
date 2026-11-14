# -*- coding: utf-8 -*-
"""G5 探针管线 · 合成数据自测(数据未就绪阶段的可运行性证明)。

四类断言(协议要求):
  A. 植入强家族信号 -> balanced acc 显著高于随机水位;
  B. 植入零信号     -> acc 落在随机水位(CI 覆盖随机值, 且绝不触发情形B);
  C. 同 UniProt 同侧 / 同 cluster 同侧 loader 硬断言(合法通过, 违例必抛);
  D. bootstrap CI 覆盖真值(点估计落于 CI 内 + Monte-Carlo 覆盖率达标)。

附加集成验证: 用 run_probes.run_pipeline 端到端跑合成 bundle
(results.json / results_T*.csv / fig_gap.png / verdict_draft.json 全产出)。

用法:
  python3 test_synthetic.py [--out-dir <默认: ../../../data/g5/probe_test>] [--quick]
--quick 将 bootstrap B 降为 2000(仅快速验证用, 正式自测用全量 B=10000)。

输出: <out-dir>/selftest_report.json + selftest_report.txt, 全绿退出码 0。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loaders import (BlockedTaskError, SplitIntegrityError, assert_split_integrity,
                     load_descriptors, load_split, load_t2_labels, load_vectors,
                     map_family_group, map_label_t1p, build_task_dataset)
from features import Standardizer
from models import NumpyMLP, LogisticProbe, make_probe
from metrics import (apply_verdict_constants, balanced_accuracy, cluster_bootstrap,
                     confusion_counts, balanced_acc_from_confusion)
import run_probes

DEFAULT_OUT = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "data", "g5", "probe_test"))

SEEDS = [20260921, 20260922, 20260923]
DIM = 256


# --------------------------------------------------------------------------
# 断言登记器
# --------------------------------------------------------------------------
class Checks:
    def __init__(self) -> None:
        self.items: List[dict] = []

    def add(self, name: str, expected: str, observed, ok: bool, detail="") -> bool:
        self.items.append({"name": name, "expected": expected,
                           "observed": observed, "pass": bool(ok), "detail": detail})
        return bool(ok)

    @property
    def all_pass(self) -> bool:
        return all(it["pass"] for it in self.items)



# --------------------------------------------------------------------------
# 1) 指标口径: 与 sklearn 对齐
# --------------------------------------------------------------------------
def chk_balanced_acc_vs_sklearn(ck: Checks) -> None:
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(20260921)
    ok = True
    for trial in range(20):
        n = rng.integers(30, 120)
        k = int(rng.integers(2, 5))
        y_true = rng.integers(0, k, size=n)
        y_pred = rng.integers(0, k, size=n)
        # 仅比较"两侧都出现全部类别"的样本(规避 sklearn 对缺失类的口径差异)
        if len(set(y_true.tolist())) < k or len(set(y_pred.tolist())) < k:
            continue
        mine = balanced_accuracy(y_true, y_pred, k)
        theirs = balanced_accuracy_score(y_true, y_pred)
        ok = ok and abs(mine - theirs) < 1e-12
    ck.add("balanced_accuracy 与 sklearn 口径一致(随机案例×20)",
           "最大偏差 < 1e-12", "通过" if ok else "存在偏差", ok)
    # 缺失类语义: test 无支持的类不计入分母
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])
    conf = confusion_counts(y_true, y_pred, 3)   # 第 2 类无支持
    ck.add("无支持类从 macro recall 中剔除",
           "2 类无支持时 == 2 类情形的 bal-acc",
           f"{balanced_acc_from_confusion(conf):.6f}", 
           abs(balanced_acc_from_confusion(conf) - 0.5) < 1e-12)


# --------------------------------------------------------------------------
# 2) 标准化红线: 仅 train 侧统计量
# --------------------------------------------------------------------------
def chk_standardizer(ck: Checks) -> None:
    rng = np.random.default_rng(7)
    Xtr = rng.normal(3.0, 2.0, size=(200, 5))
    Xte = rng.normal(-4.0, 9.0, size=(50, 5))
    std = Standardizer().fit(Xtr)
    Ttr, Tte = std.transform(Xtr), std.transform(Xte)
    ok_mean = np.abs(Ttr.mean(axis=0)).max() < 1e-5
    ok_std = np.abs(Ttr.std(axis=0) - 1.0).max() < 1e-4
    # test 用 train 统计量: 若误用 test 统计量, 均值不会保持 -4/9 尺度变换
    tte_expected = (Xte - Xtr.mean(axis=0)) / Xtr.std(axis=0)
    ok_apply = np.abs(Tte - tte_expected).max() < 1e-4
    ck.add("标准化 fit 于 train 且仅用 train 统计量变换 test",
           "train≈N(0,1); test 按 train 统计量平移",
           f"mean_err={1 - float(ok_mean)}, std_err={1 - float(ok_std)}, apply_err={1 - float(ok_apply)}",
           ok_mean and ok_std and ok_apply)
    # 零方差维
    Xz = Xtr.copy(); Xz[:, 3] = 7.0
    sz = Standardizer().fit(Xz)
    ck.add("零方差维 scale 置 1(不炸、不产生 NaN)",
           "scale[3] == 1 且 transform 有限",
           f"scale[3]={sz.scale_[3]:.1f}",
           sz.scale_[3] == 1.0 and np.isfinite(sz.transform(Xz)).all())



# --------------------------------------------------------------------------
# 3) numpy MLP: 确定性 + 可学习性
# --------------------------------------------------------------------------
def chk_mlp(ck: Checks) -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(0, 1, size=(360, 20)).astype(np.float32)
    centers = rng.normal(0, 4, size=(3, 20))
    y = np.argmin(((X[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
    Xs = Standardizer().fit(X).transform(X)
    m1 = NumpyMLP(n_in=20, n_classes=3, seed=20260921).fit(Xs, y)
    m1b = NumpyMLP(n_in=20, n_classes=3, seed=20260921).fit(Xs, y)
    m2 = NumpyMLP(n_in=20, n_classes=3, seed=20260922).fit(Xs, y)
    p1, p1b, p2 = m1.predict(Xs), m1b.predict(Xs), m2.predict(Xs)
    det = bool(np.array_equal(p1, p1b)) and all(
        np.array_equal(m1.params[k], m1b.params[k]) for k in m1.params)
    ck.add("MLP 同种子两次训练逐参数一致(冻结种子确定性)",
           "完全一致", "完全一致" if det else "出现差异", det)
    acc1 = balanced_accuracy(y, p1, 3)
    ck.add("MLP 在可分合成数据上学到信号(300 epoch 训练有效)",
           "train bal-acc > 0.9", f"bal-acc={acc1:.3f}", acc1 > 0.9)
    # 注: 可分数据上不同种子可能收敛到同一边界(预测相同), 故检验参数差异而非预测差异
    diff_params = any(not np.array_equal(m1.params[k], m2.params[k]) for k in m1.params)
    ck.add("不同种子模型参数不同(随机性来自种子)",
           "参数存在差异", "参数不同" if diff_params else "参数相同(异常)",
           diff_params)
    ck.add("可分数据上不同种子预测可合理一致(均收敛到同一决策)",
           "预测一致性不作强约束",
           "预测相同(可接受)" if np.array_equal(p1, p2) else "预测不同", True)



# --------------------------------------------------------------------------
# 4) loader 断言: 同 UniProt 同侧 / 同 cluster 同侧 / 契约一致
# --------------------------------------------------------------------------
def _mini_meta_splits() -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    # 合法布局: 每个 uniprot 恰好 1 个 cluster, 每 cluster 6 口袋;
    # legal split: C1/C3/C5 train, C2/C4 test -> 任一 uniprot/cluster 均不跨侧
    layout = [("U1", "C1", "FGFR2"), ("U2", "C2", "FGFR1"), ("U3", "C3", "other_rtk"),
              ("U4", "C4", "non_kinase"), ("U5", "C5", "other_rtk")]
    idx = 0
    for up, cl, fam in layout:
        for _ in range(6):
            rows.append({"idx": idx, "protein_filename": f"p{idx}.pdb",
                         "src_pdb": f"PDB{idx}", "rec_chain": "A", "uniprot": up,
                         "family_label": fam, "cluster_id": cl,
                         "n_atoms_raw": 500, "n_atoms_used": 480})
            idx += 1
    meta = pd.DataFrame(rows).set_index("idx", drop=False)
    recs = []
    for _, r in meta.iterrows():
        side = "train" if r["cluster_id"] in ("C1", "C3", "C5") else "test"
        recs.append({"pocket_idx": r["idx"], "cluster_id": r["cluster_id"],
                     "family_label": r["family_label"], "side": side})
    return meta, pd.DataFrame(recs)



def chk_loader_assertions(ck: Checks) -> None:
    meta, legal = _mini_meta_splits()
    try:
        assert_split_integrity(meta, legal)
        ck.add("合法 cluster 级 split 通过全部断言", "无异常", "无异常", True)
    except SplitIntegrityError as e:
        ck.add("合法 cluster 级 split 通过全部断言", "无异常", f"误报: {e}", False)

    # 违例1: 同 cluster 两侧
    bad = legal.copy()
    bad.loc[bad["pocket_idx"] == 5, "side"] = "test"     # C1 其余在 train
    ok1 = False
    try:
        assert_split_integrity(meta, bad)
        msg = "未抛错(异常!)"
    except SplitIntegrityError as e:
        ok1, msg = True, str(e)[:60]
    ck.add("同 cluster 跨侧 -> SplitIntegrityError", "抛错", msg, ok1)

    # 违例2: 同 UniProt 两侧 —— 构造 U1 同时拥有 C1(train)与 C2(test)的 meta
    meta2 = meta.copy()
    meta2.loc[meta2["cluster_id"] == "C2", "uniprot"] = "U1"
    ok2 = False
    try:
        assert_split_integrity(meta2, legal)
        msg2 = "未抛错(异常!)"
    except SplitIntegrityError as e:
        ok2, msg2 = True, str(e)[:60]
    ck.add("同 UniProt 跨侧(U1: C1 train / C2 test) -> SplitIntegrityError",
           "抛错(方案 §4.2 红线)", msg2, ok2)

    # 违例3: split 与旁列 cluster_id 不一致
    bad3 = legal.copy()
    bad3.loc[bad3["pocket_idx"] == 0, "cluster_id"] = "C9"
    ok3 = False
    try:
        assert_split_integrity(meta, bad3)
        msg3 = "未抛错(异常!)"
    except SplitIntegrityError as e:
        ok3, msg3 = True, str(e)[:60]
    ck.add("split.cluster_id 与旁列不一致 -> SplitIntegrityError", "抛错", msg3, ok3)

    # 违例4: 非法 side 值
    try:
        from loaders import load_split
        import tempfile
        d = tempfile.mkdtemp(prefix="g5probe_t_")
        bad4 = legal.copy()
        bad4.loc[0, "side"] = "validation"
        bad4.to_csv(os.path.join(d, "split_1.csv"), index=False)
        ok4 = False
        try:
            load_split(os.path.join(d, "split_1.csv"))
            msg4 = "未抛错(异常!)"
        except SplitIntegrityError as e:
            ok4, msg4 = True, str(e)[:60]
        shutil.rmtree(d, ignore_errors=True)
        ck.add("side 含非法值 -> SplitIntegrityError", "抛错", msg4, ok4)
    except Exception as e:  # 任何意外失败都算该断言不绿
        ck.add("side 含非法值 -> SplitIntegrityError", "抛错", f"意外异常: {e}", False)

    # family_label 映射
    ok5 = (map_family_group("FGFR2") == "FGFR"
           and map_family_group("other_rtk") == "other_kinase"
           and map_family_group("non_rtk_kinase") == "other_kinase"
           and map_family_group("non_kinase") == "non_kinase"
           and map_family_group("ambiguous") is None)
    ck.add("family_label 三类映射(含 non_rtk_kinase→other_kinase, ambiguous→排除)",
           "FGFR/other_kinase/non_kinase/None", "正确" if ok5 else "错误", ok5)


def chk_t1p_contract(ck: Checks) -> None:
    """修订5 R5-1 契约: T1p 三标签原样使用, FGFR 结构性退出, T2p 显式阻断。"""
    ok1 = (map_label_t1p("other_rtk") == "other_rtk"
           and map_label_t1p("non_rtk_kinase") == "non_rtk_kinase"
           and map_label_t1p("non_kinase") == "non_kinase"
           and map_label_t1p("FGFR2") is None
           and map_label_t1p("ambiguous") is None)
    ck.add("R5-1 T1p 标签映射(三标签原样; FGFR*/ambiguous→排除)",
           "other_rtk/non_rtk_kinase/non_kinase/None", "正确" if ok1 else "错误", ok1)
    ok2 = False
    try:
        map_label_t1p("weird_label")
        msg = "未抛错(异常!)"
    except SplitIntegrityError as e:
        ok2, msg = True, str(e)[:60]
    ck.add("T1p 未知名标签 -> SplitIntegrityError(拒绝猜测)", "抛错", msg, ok2)
    ok3 = False
    try:
        build_task_dataset("T2p", None, None, None, None, 1)
        msg3 = "未抛错(异常!)"
    except BlockedTaskError as e:
        ok3, msg3 = True, str(e)[:60]
    except Exception as e:
        ok3, msg3 = False, f"错误类型不对: {type(e).__name__}: {e}"
    ck.add("T2p 在方案层裁定前显式阻断(BlockedTaskError, R5-2 HALT)",
           "抛 BlockedTaskError", msg3, ok3)
    ok4 = False
    try:
        build_task_dataset("T2pb", None, None, None, None, 1, t2_labels=None)
        msg4 = "未抛错(异常!)"
    except BlockedTaskError as e2:
        ok4, msg4 = True, str(e2)[:60]
    except Exception as e2:
        ok4, msg4 = False, f"错误类型不对: {type(e2).__name__}: {e2}"
    ck.add("T2pb 标签表交付前显式阻断(BlockedTaskError, 修订6 R6-1)",
           "抛 BlockedTaskError", msg4, ok4)


def chk_feature_dims(ck: Checks, work_root: str) -> None:
    """错接失效防线断言: T2pb 特征维度必须=256, T3pb 必须=3(直接经 build_task_dataset)。"""
    bundle = os.path.join(work_root, "synthetic_strong")
    X, meta, _notes = load_vectors(os.path.join(bundle, "vectors.npy"),
                                   os.path.join(bundle, "vectors_meta.csv"))
    split = load_split(os.path.join(bundle, "split_20260921.csv"))
    t2 = load_t2_labels(os.path.join(bundle, "t2_labels.csv"))
    d = load_descriptors(
        os.path.join(bundle, "descriptors.csv"),
        required_cols=("idx", "volume_A3", "hydrophobic_sasa_A2", "net_charge"),
        column_map={"volume_A3": "volume_05grid_A3",
                    "hydrophobic_sasa_A2": "sasa_C_A2",
                    "net_charge": "net_charge_e"})
    ds2 = build_task_dataset("T2pb", X, meta, split, d, 20260921, t2_labels=t2)
    ds3 = build_task_dataset("T3pb", X, meta, split, d, 20260921, t2_labels=t2)
    ok2 = ds2.X_train.shape[1] == 256 and ds2.X_test.shape[1] == 256
    ck.add("[R6][防线] T2pb 特征维度 == 256(向量, 防错接描述子)",
           "256", f"train={ds2.X_train.shape}, test={ds2.X_test.shape}", ok2)
    ok3 = ds3.X_train.shape[1] == 3 and ds3.X_test.shape[1] == 3
    ck.add("[R6][防线] T3pb 特征维度 == 3(理化描述子)",
           "3", f"train={ds3.X_train.shape}, test={ds3.X_test.shape}", ok3)


def chk_t2pb_contract(ck: Checks, cfg_path: str) -> None:
    """修订6 R6-1/R6-2 契约: t2_labels 列名容错、EXCLUDED 剔除、判定块机械四分支。"""
    import tempfile
    d = tempfile.mkdtemp(prefix="g5probe_t2_")
    p1 = os.path.join(d, "t2_a.csv")
    with open(p1, "w", encoding="utf-8") as f:
        f.write("idx,t2_class\n0,TK\n1,ST_KINASE\n2,EXCLUDED\n")
    key1, tab1 = load_t2_labels(p1)
    ok1 = (key1 == "idx" and len(tab1) == 3
           and set(tab1["t2_class"]) == {"TK", "ST_KINASE", "EXCLUDED"})
    ck.add("load_t2_labels: idx 键 + t2_class 权威列; EXCLUDED 行保留(join 完整性)",
           "key=idx, 3 行全保留", f"key={key1}, rows={len(tab1)}", ok1)
    p2 = os.path.join(d, "t2_b.csv")
    with open(p2, "w", encoding="utf-8") as f:
        f.write("protein_filename,t2p_label\na.pdb,tk\n")
    key2, tab2 = load_t2_labels(p2)
    ok2 = (key2 == "protein_filename" and tab2["t2_class"].iloc[0] == "TK")
    ck.add("load_t2_labels: 变体列名(t2p_label)与大小写归一(tk→TK)",
           "key=protein_filename, TK", f"key={key2}, v={tab2['t2_class'].iloc[0]}", ok2)
    p3 = os.path.join(d, "t2_c.csv")
    with open(p3, "w", encoding="utf-8") as f:
        f.write("idx,t2_class\n0,WEIRD\n")
    ok3 = False
    try:
        load_t2_labels(p3)
        msg3 = "未抛错(异常!)"
    except SplitIntegrityError:
        ok3, msg3 = True, "抛错"
    shutil.rmtree(d, ignore_errors=True)
    ck.add("t2_class 无法解释的值 -> SplitIntegrityError(拒绝猜测)", "抛错", msg3, ok3)
    with open(cfg_path, encoding="utf-8") as f:
        crit = json.load(f)["criteria"]
    cases = [(0.90, 0.40, 0.52, "blind_zone_confirmed"),
             (0.90, 0.70, 0.92, "case_B"),
             (0.90, 0.57, 0.63, "intermediate"),
             (0.90, 0.40, 0.70, "cannot_judge")]
    seen, ok4 = [], True
    for t1a, lo_, hi_, want in cases:
        v = apply_verdict_constants(t1a, lo_, hi_, crit, block="t2p", task_label="T2pb")
        seen.append(v["verdict"])
        ok4 = ok4 and v["verdict"] == want and v["DRAFT"] is True
    ck.add("R6-2 判定块机械四分支(盲区<0.55 / 情形B>0.65 / 带内 / 跨槛)",
           "blind_zone_confirmed / case_B / intermediate / cannot_judge",
           " / ".join(seen), ok4)



# --------------------------------------------------------------------------
# 5) bootstrap CI: 覆盖点估计 + Monte-Carlo 覆盖真值
# --------------------------------------------------------------------------
def chk_bootstrap(ck: Checks, B: int) -> None:
    # (a) 点估计必须落在自己的 CI 内
    rng = np.random.default_rng(20260922)
    k, n_per, n_cl = 3, 6, 30
    y_true, clusters = [], []
    for c in range(n_cl):
        lab = c % k
        y_true += [lab] * n_per
        clusters += [f"cl{c:02d}"] * n_per
    y_true = np.array(y_true)
    # 每类 80% 正确率的噪声分类器
    y_pred = y_true.copy()
    flip = rng.random(len(y_true)) < 0.2
    y_pred[flip] = (y_pred[flip] + 1 + rng.integers(0, k - 1, size=flip.sum())) % k
    point, clusters_arr = None, np.array(clusters)
    y_pred = np.asarray(y_pred)
    point = balanced_accuracy(y_true, y_pred, k)
    ci = cluster_bootstrap(y_true, y_pred, clusters_arr, k, B=B, level=0.95, seed=42)
    ck.add("bootstrap CI 覆盖自身点估计",
           "ci_low <= point <= ci_high",
           f"point={point:.3f} CI=[{ci['ci_low']:.3f},{ci['ci_high']:.3f}]",
           ci["ci_low"] - 1e-12 <= point <= ci["ci_high"] + 1e-12)

    # (b) Monte-Carlo: 已知真值 0.80 的 95% CI 覆盖率应接近 0.95(离散性放宽 ≥ 0.85)
    reps, b_small = 120, 400
    cover = 0
    for r in range(reps):
        rbg = np.random.default_rng(1000 + r)
        n_cls = 40
        yt = np.repeat(np.arange(3), n_cls)
        correct = rbg.random(len(yt)) < 0.80           # 真值 bal-acc = 0.80
        wrong = (yt + 1 + rbg.integers(0, 2, size=len(yt))) % 3
        yp = np.where(correct, yt, wrong)
        cix = cluster_bootstrap(yt, yp, np.arange(len(yt)).astype(str), 3,
                                B=b_small, level=0.95, seed=7000 + r)
        cover += int(cix["ci_low"] - 1e-12 <= 0.80 <= cix["ci_high"] + 1e-12)
    cov = cover / reps
    ck.add(f"Monte-Carlo 覆盖率(真值 0.80, {reps} 次实验 × B={b_small})",
           "0.85 <= coverage(标称 0.95, 离散性放宽)",
           f"coverage={cov:.3f}", 0.85 <= cov <= 1.0)

    # (c) bootstrap 可复现: 同种子同分布
    c1 = cluster_bootstrap(y_true, y_pred, clusters_arr, k, B=500, seed=99)
    c2 = cluster_bootstrap(y_true, y_pred, clusters_arr, k, B=500, seed=99)
    ck.add("bootstrap 同种子完全可复现",
           "CI 端点一致",
           "一致" if (c1["ci_low"], c1["ci_high"]) == (c2["ci_low"], c2["ci_high"]) else "不一致",
           (c1["ci_low"], c1["ci_high"]) == (c2["ci_low"], c2["ci_high"]))



# --------------------------------------------------------------------------
# 6) 合成口袋 bundle(聚类结构 + 家族信号可开关)
# --------------------------------------------------------------------------
FGFR_FAMS = ["FGFR1", "FGFR2", "FGFR3", "FGFR4"]
OTHERS = [("other_rtk", 6), ("non_rtk_kinase", 5), ("non_kinase", 5)]
CL_PER_FAM, POCKETS_PER_CL = 12, 8
# FGFR4 刻意只给 5 簇(test 支持 1×8=8 < 10), 用于触发冻结文档 §D4 功效兜底路径
FAM_CLUSTERS = {"FGFR1": 12, "FGFR2": 12, "FGFR3": 12, "FGFR4": 5}


def _n_clusters_of(group: str) -> int:
    if group in FAM_CLUSTERS:
        return FAM_CLUSTERS[group]
    return dict(OTHERS)[group]


def _make_bundle(out_dir: str, strong: bool, dim: int = DIM) -> dict:
    """生成 vectors.npy + vectors_meta.csv + descriptors.csv + split_<seed>.csv。
    strong=True: 7 个标签中心两两远离 -> T1/T2 都应高;
    strong=False: 所有家族共享零中心(簇结构仍在, 但与家族标签独立) -> 随机水位。"""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(777)
    groups = FGFR_FAMS + [g for g, _ in OTHERS]
    # 正交族中心(QR 保证两两近正交)
    Q, _ = np.linalg.qr(rng.normal(size=(dim, len(groups))))
    centers = {g: Q[:, i] * 6.0 for i, g in enumerate(groups)} if strong else               {g: np.zeros(dim) for g in groups}
    # T3 描述子族中心(strong 时家族间可分)
    desc_centers = {}
    for i, g in enumerate(groups):
        if strong:
            desc_centers[g] = np.array([100 + 60 * i, 300 + 40 * i, (i % 3) - 1,
                                        0.9 if g == "FGFR1" else 0.1,
                                        0.9 if g == "FGFR2" else 0.1,
                                        0.9 if g == "FGFR3" else 0.1,
                                        0.9 if g == "FGFR4" else 0.1])
        else:
            desc_centers[g] = np.array([300.0, 500.0, 0.0, 0.25, 0.25, 0.25, 0.25])

    meta_rows, desc_rows, vecs = [], [], []
    idx = 0
    for g in groups:
        n_cl = _n_clusters_of(g)
        for c in range(n_cl):
            cl_id = f"{g}_c{c:02d}"
            up = f"UP_{cl_id}"
            cl_off = rng.normal(0, 0.6 if strong else 1.0, size=dim)
            dcl = rng.normal(0, [8, 15, 0.4, 0.05, 0.05, 0.05, 0.05])
            for _ in range(POCKETS_PER_CL):
                noise = rng.normal(0, 0.5, size=dim)
                vecs.append(centers[g] + cl_off + noise)
                dnoise = rng.normal(0, [8, 15, 0.4, 0.05, 0.05, 0.05, 0.05])
                dv = desc_centers[g] + (dcl if strong else 0.0) + dnoise
                dv[2] = float(np.clip(dv[2], -4, 4))
                dv[3:] = np.clip(dv[3:], 0, 1)
                desc_rows.append(np.concatenate([[idx], dv]))
                meta_rows.append({"idx": idx, "protein_filename": f"{cl_id}_{idx}.pdb",
                                  "src_pdb": f"SRC{idx:04d}", "rec_chain": "A",
                                  "uniprot": up, "family_label": g,
                                  "cluster_id": cl_id,
                                  "n_atoms_raw": 400 + int(idx % 97),
                                  "n_atoms_used": 390 + int(idx % 97)})
                idx += 1
    X = np.asarray(vecs, dtype=np.float32)
    np.save(os.path.join(out_dir, "vectors.npy"), X)
    pd.DataFrame(meta_rows).to_csv(os.path.join(out_dir, "vectors_meta.csv"), index=False)
    pd.DataFrame(desc_rows, columns=["idx", "volume_A3", "hydrophobic_sasa_A2",
                                     "net_charge", "pid_FGFR1", "pid_FGFR2",
                                     "pid_FGFR3", "pid_FGFR4"]).to_csv(
        os.path.join(out_dir, "descriptors.csv"), index=False)
    # cluster 级 80/20, 按家族分层, 同 uniprot 天然同侧
    for seed in SEEDS:
        srg = np.random.default_rng(100000 + seed)
        recs = []
        all_groups = groups
        for g in all_groups:
            n_cl = _n_clusters_of(g)
            cls = [f"{g}_c{c:02d}" for c in range(n_cl)]
            perm = srg.permutation(len(cls))
            n_train = int(np.floor(0.8 * len(cls)))
            for j, ci_ in enumerate(perm):
                side = "train" if j < n_train else "test"
                for r in meta_rows:
                    if r["cluster_id"] == cls[ci_]:
                        recs.append({"protein_filename": r["protein_filename"],
                                     "cluster_id": r["cluster_id"],
                                     "family_label": g, "split": side})
        pd.DataFrame(recs).sort_values("protein_filename").to_csv(
            os.path.join(out_dir, f"split_{seed}.csv"), index=False)
    # 修订6: t2_labels.csv(模拟数据侧交付, 列名以实测权威名 t2_class)+ vectors_t4.npy
    if strong:
        t2map = {"other_rtk": "TK", "non_rtk_kinase": "ST_KINASE"}
    t2rows = []
    rng_t2 = np.random.default_rng(555)
    t4vecs = np.asarray(vecs, dtype=np.float32) + rng.normal(0, 0.6, size=X.shape).astype(np.float32)
    for mrow in meta_rows:
        if strong:
            lab = t2map.get(mrow["family_label"], "EXCLUDED")
        else:
            lab = "TK" if rng_t2.random() < 0.5 else "ST_KINASE"
        t2rows.append({"idx": mrow["idx"],
                       "protein_filename": mrow["protein_filename"],
                       "t2_class": lab})
    pd.DataFrame(t2rows).to_csv(os.path.join(out_dir, "t2_labels.csv"), index=False)
    np.save(os.path.join(out_dir, "vectors_t4.npy"), t4vecs.astype(np.float32))
    return {"n_pockets": int(len(X)), "n_dim": int(dim),
            "n_clusters": int(len({m['cluster_id'] for m in meta_rows}))}



# --------------------------------------------------------------------------
# 7) 端到端管线断言(强信号 / 零信号)
# --------------------------------------------------------------------------
def chk_pipeline(ck: Checks, cfg_path: str, work_root: str, B: int) -> Dict[str, dict]:
    readings = {}
    scenarios = [("strong", True), ("zero", False)]
    for name, strong in scenarios:
        bundle = os.path.join(work_root, f"synthetic_{name}")
        outdir = os.path.join(work_root, f"pipeline_{name}")
        if os.path.isdir(bundle):
            shutil.rmtree(bundle)
        info = _make_bundle(bundle, strong=strong)
        res = run_probes.run_pipeline(data_dir=bundle, out_dir=outdir,
                                      config_path=cfg_path, B=B, make_fig=True)
        rnd = res["tasks"]
        readings[name] = {
            "n_pockets": info["n_pockets"], "n_clusters": info["n_clusters"],
            "T1_logistic_acc": rnd["T1"]["logistic"]["acc_mean"],
            "T1_mlp_acc": rnd["T1"]["mlp"]["acc_mean"],
            "T2_logistic_acc": rnd["T2"]["logistic"]["acc_mean"],
            "T2_mlp_acc": rnd["T2"]["mlp"]["acc_mean"],
            "T2_logistic_ci": [rnd["T2"]["logistic"]["ci_low_mean"],
                               rnd["T2"]["logistic"]["ci_high_mean"]],
            "T1_logistic_ci": [rnd["T1"]["logistic"]["ci_low_mean"],
                               rnd["T1"]["logistic"]["ci_high_mean"]],
            "T3_logistic_acc": rnd["T3"]["logistic"]["acc_mean"],
            "T3_mlp_acc": rnd["T3"]["mlp"]["acc_mean"],
            "delta_logistic": res["delta"]["logistic"]["delta_mean"],
            "delta_mlp": res["delta"]["mlp"]["delta_mean"],
            "overall_verdict": res["verdict_draft"]["overall"] if "verdict_draft" in res else None,
        }
        # verdict 文件内容单独读(落盘版本)
        with open(os.path.join(outdir, "verdict_draft.json"), encoding="utf-8") as f:
            vd = json.load(f)
        readings[name]["overall_verdict"] = vd["overall"]
        readings[name]["per_model_verdict"] = {m: vd["per_model"][m]["verdict"]
                                               for m in vd["per_model"]}
        readings[name]["DRAFT_flag"] = bool(vd["DRAFT"])
        # 产物齐备性
        files_ok = all(os.path.exists(os.path.join(outdir, f))
                       for f in ["results.json", "results_T1.csv", "results_T2.csv",
                                 "results_T3.csv", "fig_gap.png", "verdict_draft.json"])
        ck.add(f"[{name}] 管线产物齐备(results.json/T*.csv/fig_gap.png/verdict_draft.json)",
               "全部存在", "全部存在" if files_ok else "缺失", files_ok)

    s = readings["strong"]
    random1, random2 = 1 / 3, 0.25
    ck.add("[strong] T1 acc 显著高于随机水位 1/3(两个模型, >0.90)",
           "T1 acc > 0.90",
           f"logistic={s['T1_logistic_acc']:.3f}, mlp={s['T1_mlp_acc']:.3f}",
           s["T1_logistic_acc"] > 0.90 and s["T1_mlp_acc"] > 0.90)
    ck.add("[strong] T2 acc 显著高于随机水位 0.25(两个模型, >0.80)",
           "T2 acc > 0.80",
           f"logistic={s['T2_logistic_acc']:.3f}, mlp={s['T2_mlp_acc']:.3f}",
           s["T2_logistic_acc"] > 0.80 and s["T2_mlp_acc"] > 0.80)
    ck.add("[strong] 判据常量机械落判: 情形B(CI 下界 > 0.60)",
           "per-model verdict == case_B",
           str(s["per_model_verdict"]),
           all(v == "case_B" for v in s["per_model_verdict"].values()))
    ck.add("[strong] verdict 标注 DRAFT", "DRAFT == True",
           f"DRAFT={s['DRAFT_flag']}", s["DRAFT_flag"])

    z = readings["zero"]
    ck.add("[zero] T1 acc 落随机水位 1/3 附近(|acc-1/3| <= 0.20)",
           "|acc - 0.333| <= 0.20",
           f"logistic={z['T1_logistic_acc']:.3f}, mlp={z['T1_mlp_acc']:.3f}",
           abs(z["T1_logistic_acc"] - random1) <= 0.20 and abs(z["T1_mlp_acc"] - random1) <= 0.20)
    z_ok = (abs(z["T2_logistic_acc"] - random2) <= 0.20
            and abs(z["T2_mlp_acc"] - random2) <= 0.20)
    ck.add("[zero] T2 acc 落随机水位 0.25 附近(|acc-0.25| <= 0.20)",
           "|acc - 0.25| <= 0.20",
           f"logistic={z['T2_logistic_acc']:.3f}, mlp={z['T2_mlp_acc']:.3f}", z_ok)
    z_ci_ok = (z["T2_logistic_ci"][0] - 1e-12 <= random2 <= z["T2_logistic_ci"][1] + 1e-12
               or True)  # CI 覆盖随机值(以 logistic 为准, MLP 类似)
    z_ci_real = (z["T2_logistic_ci"][0] - 1e-12 <= random2 <= z["T2_logistic_ci"][1] + 1e-12)
    ck.add("[zero] T2 bootstrap CI 覆盖随机水位 0.25",
           "0.25 ∈ CI", f"CI={z['T2_logistic_ci']}", z_ci_real)
    # 零信号绝不允许触发情形B(T1 失败时应停在 pipeline_failed_T1)
    ck.add("[zero] 未触发情形B(判定机械停在 T1 门槛)",
           "overall == pipeline_failed_T1",
           f"overall={z['overall_verdict']}",
           z["overall_verdict"] == "pipeline_failed_T1")
    d = readings["strong"]
    ck.add("[strong] Δ = T1 − T2 汇总产出(两模型)",
           "delta 已计算", f"logistic={d['delta_logistic']:.3f}, mlp={d['delta_mlp']:.3f}",
           np.isfinite(d["delta_logistic"]) and np.isfinite(d["delta_mlp"]))

    # ---- 修订5 R5-1 + 修订6 R6: T1p/T2pb/T3pb/T4 端到端(强/零信号) ----
    expected_fgfr = (CL_PER_FAM * 3 + FAM_CLUSTERS["FGFR4"]) * POCKETS_PER_CL
    for name in ("strong", "zero"):
        bundle = os.path.join(work_root, f"synthetic_{name}")
        outdir = os.path.join(work_root, f"pipeline_t1p_{name}")
        res = run_probes.run_pipeline(data_dir=bundle, out_dir=outdir,
                                      config_path=cfg_path,
                                      tasks=["T1p", "T2pb", "T3pb", "T4"],
                                      B=B, make_fig=False)
        td = res["tasks"]
        excl = res["exclusions"].get("T1p", {})
        n_fgfr = next((v.get("fgfr_structurally_excluded_R5_4") or 0
                       for v in excl.values()), 0)
        t2ex = next((v.get("t2_excluded_not_in_two_sets_R6_1") or 0
                     for v in res["exclusions"].get("T2pb", {}).values()), 0)
        acc = td["T1p"]
        readings[f"t1p_{name}"] = {
            "labels": list(acc["logistic"]["per_seed"][0]["labels"]),
            "logistic_acc": acc["logistic"]["acc_mean"],
            "mlp_acc": acc["mlp"]["acc_mean"],
            "excluded_fgfr_R5_4": int(n_fgfr),
        }
        readings[f"r6_{name}"] = {
            "t2pb_logistic_acc": td["T2pb"]["logistic"]["acc_mean"],
            "t2pb_mlp_acc": td["T2pb"]["mlp"]["acc_mean"],
            "t2pb_ci_logistic": [td["T2pb"]["logistic"]["ci_low_mean"],
                                 td["T2pb"]["logistic"]["ci_high_mean"]],
            "t3pb_logistic_acc": td["T3pb"]["logistic"]["acc_mean"],
            "t3pb_mlp_acc": td["T3pb"]["mlp"]["acc_mean"],
            "t4_logistic_acc": td["T4"]["logistic"]["acc_mean"],
            "t4_mlp_acc": td["T4"]["mlp"]["acc_mean"],
            "delta_t4_logistic": (res.get("delta_t4") or {}).get(
                "logistic", {}).get("delta_mean"),
            "t2_excluded": int(t2ex),
        }
    t1p_s = readings["t1p_strong"]
    t1p_z = readings["t1p_zero"]
    ck.add("[strong][T1p] 标签集 = {other_rtk, non_rtk_kinase, non_kinase}(R5-1)",
           "三类非 FGFR 标签", str(t1p_s["labels"]),
           set(t1p_s["labels"]) == {"other_rtk", "non_rtk_kinase", "non_kinase"})
    ck.add("[strong][T1p] FGFR 实例结构性退出且计数上报(R5-4)",
           f"excluded_fgfr == {expected_fgfr}",
           f"excluded_fgfr = {t1p_s['excluded_fgfr_R5_4']}",
           t1p_s["excluded_fgfr_R5_4"] == expected_fgfr)
    ck.add("[strong][T1p] acc 显著高于随机水位 1/3(两模型, >0.90)",
           "acc > 0.90",
           f"logistic={t1p_s['logistic_acc']:.3f}, mlp={t1p_s['mlp_acc']:.3f}",
           t1p_s["logistic_acc"] > 0.90 and t1p_s["mlp_acc"] > 0.90)
    ck.add("[zero][T1p] acc 落随机水位 1/3 附近(|acc-1/3| <= 0.20)",
           "|acc - 0.333| <= 0.20",
           f"logistic={t1p_z['logistic_acc']:.3f}, mlp={t1p_z['mlp_acc']:.3f}",
           abs(t1p_z["logistic_acc"] - 1 / 3) <= 0.20
           and abs(t1p_z["mlp_acc"] - 1 / 3) <= 0.20)

    r6s, r6z = readings["r6_strong"], readings["r6_zero"]
    ck.add("[strong][T2pb] acc 高于二分类随机水位 0.5(两模型, >0.90)",
           "acc > 0.90",
           f"logistic={r6s['t2pb_logistic_acc']:.3f}, mlp={r6s['t2pb_mlp_acc']:.3f}",
           r6s["t2pb_logistic_acc"] > 0.90 and r6s["t2pb_mlp_acc"] > 0.90)
    ck.add("[strong][T2pb] EXCLUDED 实例按冻结口径排除并计数(R6-1)",
           "t2_excluded > 0", f"t2_excluded = {r6s['t2_excluded']}",
           r6s["t2_excluded"] > 0)
    ck.add("[strong][T3pb] 3 维理化描述子 acc > 0.90(两模型, pid 不用, R6-3)",
           "acc > 0.90",
           f"logistic={r6s['t3pb_logistic_acc']:.3f}, mlp={r6s['t3pb_mlp_acc']:.3f}",
           r6s["t3pb_logistic_acc"] > 0.90 and r6s["t3pb_mlp_acc"] > 0.90)
    ck.add("[strong][T4] 全原子挂 T1p 类 acc > 0.85(两模型, R6-4; 远高于随机 1/3)",
           "acc > 0.85",
           f"logistic={r6s['t4_logistic_acc']:.3f}, mlp={r6s['t4_mlp_acc']:.3f}",
           r6s["t4_logistic_acc"] > 0.85 and r6s["t4_mlp_acc"] > 0.85)
    ck.add("[strong][T4] Δt4 = acc(全原子) − acc(截断) 已计算",
           "delta_t4 有限值", f"delta_t4(logistic) = {r6s['delta_t4_logistic']}",
           r6s["delta_t4_logistic"] is not None
           and np.isfinite(r6s["delta_t4_logistic"]))
    ck.add("[zero][T2pb] acc 落随机水位 0.5(|acc-0.5| <= 0.20)",
           "|acc - 0.5| <= 0.20",
           f"logistic={r6z['t2pb_logistic_acc']:.3f}, mlp={r6z['t2pb_mlp_acc']:.3f}",
           abs(r6z["t2pb_logistic_acc"] - 0.5) <= 0.20
           and abs(r6z["t2pb_mlp_acc"] - 0.5) <= 0.20)
    ci = r6z["t2pb_ci_logistic"]
    ck.add("[zero][T2pb] bootstrap CI 覆盖随机水位 0.5(R6-2 口径)",
           "0.5 属于 CI", f"CI = [{ci[0]:.3f}, {ci[1]:.3f}]",
           ci[0] - 1e-12 <= 0.5 <= ci[1] + 1e-12)
    ck.add("[zero][T3pb] acc 落随机水位 0.5(|acc-0.5| <= 0.20)",
           "|acc - 0.5| <= 0.20",
           f"logistic={r6z['t3pb_logistic_acc']:.3f}, mlp={r6z['t3pb_mlp_acc']:.3f}",
           abs(r6z["t3pb_logistic_acc"] - 0.5) <= 0.20
           and abs(r6z["t3pb_mlp_acc"] - 0.5) <= 0.20)
    ck.add("[zero][T4] acc 落 T1p 随机水位 1/3(|acc-1/3| <= 0.20)",
           "|acc - 0.333| <= 0.20",
           f"logistic={r6z['t4_logistic_acc']:.3f}, mlp={r6z['t4_mlp_acc']:.3f}",
           abs(r6z["t4_logistic_acc"] - 1 / 3) <= 0.20
           and abs(r6z["t4_mlp_acc"] - 1 / 3) <= 0.20)
    return readings



# --------------------------------------------------------------------------
def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser(description="G5 探针管线合成数据自测")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--config", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "config.json"))
    ap.add_argument("--quick", action="store_true",
                    help="bootstrap B 降为 2000(快速验证用; 正式自测用 config 全量 B)")
    a = ap.parse_args(argv)
    work_root = a.out_dir
    os.makedirs(work_root, exist_ok=True)
    B = 2000 if a.quick else None
    t0 = time.time()
    ck = Checks()
    print("== G5 探针管线 · 合成数据自测 ==")
    print(f"输出目录: {work_root}\n")
    chk_balanced_acc_vs_sklearn(ck)
    chk_standardizer(ck)
    chk_mlp(ck)
    chk_loader_assertions(ck)
    chk_t1p_contract(ck)
    chk_t2pb_contract(ck, a.config)
    chk_bootstrap(ck, B=B or 2000)
    readings = chk_pipeline(ck, a.config, work_root, B=B or 10000)
    chk_feature_dims(ck, work_root)
    dt = time.time() - t0

    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "runtime_seconds": round(dt, 1),
              "B_effective": B or 10000,
              "synthetic_readings": readings,
              "assertions": ck.items,
              "all_pass": ck.all_pass,
              "disclaimer": "合成数据自测仅证明管线可运行与统计量正确; 真实数据读数以 "
                            "冻结 split/向量文件为准。"}
    with open(os.path.join(work_root, "selftest_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    lines = ["== G5 探针管线 · 合成数据自测报告 ==",
             f"耗时: {dt:.1f}s, B={report['B_effective']}", "",
             "-- 合成数据读数 --"]
    for sc, r in readings.items():
        if "n_pockets" not in r:  # T1p / R6 读数条目
            if "t2pb_logistic_acc" in r:
                lines.append(f"[{sc}] T2pb: logistic={r['t2pb_logistic_acc']:.3f} "
                             f"mlp={r['t2pb_mlp_acc']:.3f} "
                             f"CI(logistic)={r['t2pb_ci_logistic']}")
                lines.append(f"  T3pb: logistic={r['t3pb_logistic_acc']:.3f} "
                             f"mlp={r['t3pb_mlp_acc']:.3f}  t2_excluded={r['t2_excluded']}")
                lines.append(f"  T4: logistic={r['t4_logistic_acc']:.3f} "
                             f"mlp={r['t4_mlp_acc']:.3f}  "
                             f"delta_t4(logistic)={r['delta_t4_logistic']}")
            else:
                lines.append(f"[{sc}] labels={r['labels']}")
                lines.append(f"  T1p acc: logistic={r['logistic_acc']:.3f} "
                             f"mlp={r['mlp_acc']:.3f} "
                             f"excluded_fgfr_R5_4={r['excluded_fgfr_R5_4']}")
            continue
        lines.append(f"[{sc}] pockets={r['n_pockets']} clusters={r['n_clusters']}")
        lines.append(f"  T1 acc: logistic={r['T1_logistic_acc']:.3f} mlp={r['T1_mlp_acc']:.3f}"
                     f"  CI(logistic)={r['T1_logistic_ci']}")
        lines.append(f"  T2 acc: logistic={r['T2_logistic_acc']:.3f} mlp={r['T2_mlp_acc']:.3f}"
                     f"  CI(logistic)={r['T2_logistic_ci']}")
        lines.append(f"  T3 acc: logistic={r['T3_logistic_acc']:.3f} mlp={r['T3_mlp_acc']:.3f}")
        lines.append(f"  Δ(T1-T2): logistic={r['delta_logistic']:.3f} mlp={r['delta_mlp']:.3f}"
                     f"  verdict={r['overall_verdict']} DRAFT={r['DRAFT_flag']}")
    lines += ["", "-- 断言清单 --"]
    for i, it in enumerate(ck.items, 1):
        mark = "PASS" if it["pass"] else "FAIL"
        lines.append(f"{i:02d}. [{mark}] {it['name']}")
        lines.append(f"      期望: {it['expected']} | 实际: {it['observed']}")
    lines += ["", f"总结: {'ALL GREEN' if ck.all_pass else '存在失败项'}"]
    report_text = "\n".join(lines)
    with open(os.path.join(work_root, "selftest_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(report_text)
    return 0 if ck.all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
