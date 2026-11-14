# -*- coding: utf-8 -*-
"""G5 探针管线 · 特征装配与标准化。

红线(冻结文档 §D2):标准化统计量仅 fit 于 train 侧。
T3 描述子顺序 = 冻结文档 §D1:体积 / 疏水SASA / 净电荷 / 4 维序列 identity。
(描述子本身由提取阶段随行落盘, 见修订1附带澄清; 本模块只做装配与标准化。)
"""
from __future__ import annotations

import numpy as np


class Standardizer:
    """z-score 标准化;fit 一次,之后仅 transform。零方差维度的 scale 置 1。"""

    def __init__(self) -> None:
        self.mean_ = None
        self.scale_ = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0, ddof=0)
        std = np.where(std > 0, std, 1.0)
        self.scale_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Standardizer 未 fit(红线: 统计量只能来自 train 侧)")
        X = np.asarray(X, dtype=np.float64)
        return ((X - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def state(self) -> dict:
        return {"mean": None if self.mean_ is None else self.mean_.tolist(),
                "scale": None if self.scale_ is None else self.scale_.tolist()}



T3_DESCRIPTOR_ORDER = ("volume_A3", "hydrophobic_sasa_A2", "net_charge",
                       "pid_FGFR1", "pid_FGFR2", "pid_FGFR3", "pid_FGFR4")



def assemble_t3(descriptors, idx) -> np.ndarray:
    """按冻结 §D1 顺序装配 T3 描述子矩阵 (len(idx), 7), float32。"""
    dsub = descriptors.loc[idx]
    return dsub[list(T3_DESCRIPTOR_ORDER)].to_numpy(dtype=np.float32)
