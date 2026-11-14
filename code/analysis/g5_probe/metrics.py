# -*- coding: utf-8 -*-
"""G5 探针管线 · 指标与统计(冻结文档 §D3)。

* 点估计: balanced accuracy(macro recall, 仅计 test 侧有支持的类);
* 95% CI: cluster 级 bootstrap(B=10000, test cluster 有放回, percentile 法);
* Delta = T1_acc - T2_acc: T1/T2 各自 test 集独立 bootstrap(非配对, 口径注记);
* 混淆矩阵: 逐对家族计数与行归一化, 支持跨种子平均。
随机性: 所有 bootstrap 种子由调用方显式给定, 保证结果可复现。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np



def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """行=真实类, 列=预测类的计数矩阵。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true/y_pred 形状不一致")
    k = int(n_classes)
    conf = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    return conf.astype(np.int64)



def balanced_acc_from_confusion(conf: np.ndarray) -> float:
    """macro recall over 有真实支持的类(sklearn balanced_accuracy 同口径:
    未被训练到的类若出现在 test, 其 recall=0 计入分母; 若 test 无支持则剔除)。"""
    conf = np.asarray(conf, dtype=np.float64)
    support = conf.sum(axis=1)
    mask = support > 0
    if not mask.any():
        return float("nan")
    recall = np.zeros(conf.shape[0])
    recall[mask] = conf[mask, np.arange(conf.shape[1])[mask]] / support[mask]
    return float(recall[mask].mean())



def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return balanced_acc_from_confusion(confusion_counts(y_true, y_pred, n_classes))



class _ClusterIndex:
    """cluster -> 样本索引, 预编译加速 bootstrap。"""

    def __init__(self, cluster_ids: Sequence[str]) -> None:
        ids = np.asarray(cluster_ids)
        self.order, self.inverse = np.unique(ids, return_inverse=True)
        n_cl = len(self.order)
        counts = np.bincount(self.inverse, minlength=n_cl)
        self.starts = np.concatenate([[0], np.cumsum(counts)])
        argsort = np.argsort(self.inverse, kind="stable")
        self.sorted_idx = argsort

    def gather(self, cluster_pick: np.ndarray) -> np.ndarray:
        """给定(有放回抽中的)cluster 序号, 返回拼接后的样本索引。"""
        lens = self.starts[cluster_pick + 1] - self.starts[cluster_pick]
        offsets = np.repeat(self.starts[cluster_pick], lens)
        within = np.concatenate([np.arange(L) for L in lens]) if len(lens) else np.array([], dtype=int)
        return self.sorted_idx[offsets + within]



def cluster_bootstrap(y_true: np.ndarray,
                      y_pred: np.ndarray,
                      cluster_ids: Sequence[str],
                      n_classes: int,
                      B: int = 10000,
                      level: float = 0.95,
                      seed: int = 0) -> Dict[str, float]:
    """cluster 级 bootstrap CI(percentile)。返回 {point, ci_low, ci_high}。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    ci = _ClusterIndex(cluster_ids)
    n_cl = len(ci.order)
    point = balanced_accuracy(y_true, y_pred, n_classes)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    stats = np.empty(int(B), dtype=np.float64)
    for b in range(int(B)):
        pick = rng.integers(0, n_cl, size=n_cl)
        idx = ci.gather(pick)
        stats[b] = balanced_acc_from_confusion(
            confusion_counts(y_true[idx], y_pred[idx], n_classes))
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi)}



def bootstrap_delta(y1: np.ndarray, p1: np.ndarray, c1: Sequence[str],
                    y2: np.ndarray, p2: np.ndarray, c2: Sequence[str],
                    n_classes_t1: int, n_classes_t2: int,
                    B: int = 10000, level: float = 0.95,
                    seed_t1: int = 0, seed_t2: int = 0) -> Dict[str, float]:
    """Delta = acc(T1) - acc(T2) 的独立 bootstrap CI。

    口径注记(冻结文档 §D3): T1 与 T2 的 test 集不同, 各自独立重采样,
    delta 分布由两条独立 replicate 链相减得到, 非配对设计。
    n_classes_t1 / n_classes_t2 分别为两侧任务的类别数(T1=3, T2=4)。
    """
    ci = _ClusterIndex(c1)
    cj = _ClusterIndex(c2)
    rng1 = np.random.Generator(np.random.PCG64(int(seed_t1)))
    rng2 = np.random.Generator(np.random.PCG64(int(seed_t2)))
    n1, n2 = len(ci.order), len(cj.order)
    point = (balanced_accuracy(y1, p1, n_classes_t1)
             - balanced_accuracy(y2, p2, n_classes_t2))
    stats = np.empty(int(B), dtype=np.float64)
    y1 = np.asarray(y1, dtype=np.int64); p1 = np.asarray(p1, dtype=np.int64)
    y2 = np.asarray(y2, dtype=np.int64); p2 = np.asarray(p2, dtype=np.int64)
    for b in range(int(B)):
        pick1 = rng1.integers(0, n1, size=n1)
        idx1 = ci.gather(pick1)
        pick2 = rng2.integers(0, n2, size=n2)
        idx2 = cj.gather(pick2)
        a1 = balanced_acc_from_confusion(confusion_counts(y1[idx1], p1[idx1], n_classes_t1))
        a2 = balanced_acc_from_confusion(confusion_counts(y2[idx2], p2[idx2], n_classes_t2))
        stats[b] = a1 - a2
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi)}



def average_confusions(confs: Sequence[np.ndarray]) -> Dict[str, list]:
    """跨种子平均混淆矩阵: 计数均值 + 行归一化均值。"""
    stack = np.stack([np.asarray(c, dtype=np.float64) for c in confs], axis=0)
    counts_mean = stack.mean(axis=0)
    rs = counts_mean.sum(axis=1, keepdims=True)
    rownorm = np.divide(counts_mean, np.where(rs > 0, rs, 1.0))
    return {"counts_mean": counts_mean.tolist(),
            "rownormalized_mean": rownorm.tolist()}



def bootstrap_seed(master_seed: int, task: str, model: str, kind: str) -> int:
    """确定性派生 bootstrap 种子(同一 (种子,任务,模型) 每次运行完全一致)。"""
    t = {"T1": 1, "T2": 2, "T3": 3, "pair": 4,
         "T1p": 5, "T2p": 6, "T3p": 7,
         "T2pb": 8, "T3pb": 9, "T4": 10}[task]
    m = {"logistic": 1, "mlp": 2}[model]
    kk = {"ci": 11, "delta_t1": 21, "delta_t2": 22, "coverage": 31}[kind]
    return (int(master_seed) * 1_000_003 + t * 977 + m * 97 + kk) % (2 ** 31)



def summarize_seeds(per_seed: List[dict]) -> Dict[str, float]:
    """3 种子聚合: acc mean/std 与 CI 端点均值(端点取均值为实现层口径, 见 README)。"""
    accs = np.asarray([r["acc"] for r in per_seed], dtype=np.float64)
    lo = np.asarray([r["ci_low"] for r in per_seed], dtype=np.float64)
    hi = np.asarray([r["ci_high"] for r in per_seed], dtype=np.float64)
    return {"acc_mean": float(accs.mean()), "acc_std": float(accs.std(ddof=0)),
            "ci_low_mean": float(lo.mean()), "ci_high_mean": float(hi.mean()),
            "ci_low_min": float(lo.min()), "ci_high_max": float(hi.max()),
            "n_seeds": int(len(per_seed))}



def apply_verdict_constants(t1_acc_mean: float,
                            t2_ci_low: float,
                            t2_ci_high: float,
                            criteria: dict,
                            block: Optional[str] = None,
                            task_label: str = "T2") -> dict:
    """仅按冻结常量机械落判(产出物一律标注 DRAFT, 供人工复核)。

    block=None 用方案 §1 原门槛(0.35/0.60, 随机水位 25%);
    block="t2p" 用修订6 R6-2 二分类门槛(0.55/0.65, 随机水位 0.5, 预先注册)。
    规则序(方案 §1 同构 + D5 纪律):
      前置  T1 mean < 0.80        -> 管线问题, 判定不适用
      1     CI 上界 < 盲区阈值    -> 盲区成立(H2, 情形A候选)
      2     CI 下界 > 可分阈值    -> 情形B(H2')
      3     CI 端点均在带内       -> 中间态(H3, 情形C候选)
      4     其余(CI 跨门槛)      -> 无法判定(D5)
    """
    if block:
        blind = float(criteria[block]["blind_ci_upper_lt"])
        case_b = float(criteria[block]["case_b_ci_lower_gt"])
    else:
        blind = float(criteria["t2_blind_ci_upper_lt"])
        case_b = float(criteria["t2_case_b_ci_lower_gt"])
    t1_pass = bool(t1_acc_mean >= float(criteria["t1_pass_min_balanced_acc"]))
    if not t1_pass:
        verdict, rule = "pipeline_failed_T1", "H1"
        narrative = ("T1 balanced acc 低于 0.80 门槛(方案 §1 H1): 表示/探针管线本身有问题, "
                     "先修管线再谈判别任务; 本次判定不适用。")
    elif t2_ci_high < blind:
        verdict, rule = "blind_zone_confirmed", "H2"
        narrative = (f"{task_label} 95%CI 上界 < {blind}(近随机): 判别崩塌, "
                     f"盲区成立(情形A候选)。")
    elif t2_ci_low > case_b:
        verdict, rule = "case_B", "H2'"
        narrative = (f"{task_label} 95%CI 下界 > {case_b}: 充分可分(证伪盲区), "
                     f"情形B —— 停止叙事写作, 报定稿裁定(D5)。")
    elif t2_ci_low >= blind and t2_ci_high <= case_b:
        verdict, rule = "intermediate", "H3"
        narrative = (f"{task_label} 95%CI 完全落在 [{blind}, {case_b}]: 中间态, "
                     f"逐对混淆矩阵定位可分子结构(情形C候选)。")
    else:
        verdict, rule = "cannot_judge", "D5"
        narrative = f"{task_label} 95%CI 跨越预注册门槛: 如实「无法判定」(D5 纪律)。"
    return {"DRAFT": True,
            "verdict": verdict,
            "rule": rule,
            "criteria_block": block or "t2_default",
            "narrative": narrative,
            "inputs": {"t1_acc_mean": float(t1_acc_mean),
                       "t2_ci_low": float(t2_ci_low),
                       "t2_ci_high": float(t2_ci_high)},
            "disclaimer": "DRAFT 判定仅按冻结常量机械落判, 仅供人工复核, 非最终判定。"}
