# -*- coding: utf-8 -*-
"""G5 探针管线 · 弱容量探针模型。

冻结文档 §D2 + 修订1:
  logistic : sklearn LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000)
  mlp      : numpy 手写单隐层(64 单元, ReLU), Adam(lr=1e-3, weight_decay=1e-4),
             batch 256, 固定 300 epoch, 无早停; 随机性全部来自冻结种子。

实现层注记(规格沉默处的选择, 已在 README 登记):
  * weight_decay 采用 L2 并入梯度的语义(torch optim.Adam 同名参数语义);
  * MLP 不做类权重(规格仅对 logistic 规定 class_weight='balanced');
  * 输入标准化在管线层完成且仅用 train 侧统计量, 模型只接收标准化后特征。
弱容量红线: 禁深模型 / 禁特征选择 / 禁调参搜索 —— 本文件不提供任何超参搜索接口。
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(int(seed)))



class LogisticProbe:
    """冻结超参的 logistic 探针。"""

    def __init__(self, n_classes: int, seed: int, C: float = 1.0,
                 class_weight: Optional[str] = "balanced", max_iter: int = 1000) -> None:
        self.n_classes = n_classes
        self.seed = seed
        self.clf = LogisticRegression(C=C, class_weight=class_weight,
                                      max_iter=max_iter, solver="lbfgs",
                                      random_state=int(seed))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticProbe":
        self.clf.fit(np.asarray(X, dtype=np.float64), np.asarray(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(np.asarray(X, dtype=np.float64)).astype(np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(np.asarray(X, dtype=np.float64))



class NumpyMLP:
    """手写前向 + 反向的 softmax 交叉熵 MLP(单隐层, ReLU)。

    结构: Linear(D,64) -> ReLU -> Linear(64,K);损失 = batch 平均 CE。
    优化: Adam(b1=0.9, b2=0.999, eps=1e-8), weight_decay 以 L2 并入梯度。
    确定性: 初始化与每 epoch 的 batch 洗牌全部来自 np.random.Generator(PCG64(seed))。
    """

    def __init__(self, n_in: int, n_classes: int, seed: int,
                 hidden: int = 64, lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 256, epochs: int = 300,
                 class_weight: Optional[np.ndarray] = None) -> None:
        self.n_in, self.n_classes, self.seed = int(n_in), int(n_classes), int(seed)
        self.hidden, self.lr, self.wd = int(hidden), float(lr), float(weight_decay)
        self.batch_size, self.epochs = int(batch_size), int(epochs)
        self.class_weight = None if class_weight is None else np.asarray(class_weight, dtype=np.float64)
        self._rng = _rng(seed)
        self._init_params()

    # ---- 参数初始化(He-normal) ------------------------------------------
    def _init_params(self) -> None:
        rng = self._rng
        W1 = rng.normal(0.0, np.sqrt(2.0 / self.n_in), size=(self.n_in, self.hidden))
        b1 = np.zeros(self.hidden)
        W2 = rng.normal(0.0, np.sqrt(2.0 / self.hidden), size=(self.hidden, self.n_classes))
        b2 = np.zeros(self.n_classes)
        self.params = {"W1": W1.astype(np.float64), "b1": b1,
                       "W2": W2.astype(np.float64), "b2": b2}
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    # ---- 前向 -------------------------------------------------------------
    @staticmethod
    def _forward(params: dict, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Z1 = X @ params["W1"] + params["b1"]
        H = np.maximum(Z1, 0.0)
        Z2 = H @ params["W2"] + params["b2"]
        return Z1, Z2

    @staticmethod
    def _softmax(Z: np.ndarray) -> np.ndarray:
        Z = Z - Z.max(axis=1, keepdims=True)
        e = np.exp(Z)
        return e / e.sum(axis=1, keepdims=True)

    # ---- 训练 -------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyMLP":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n = X.shape[0]
        Y = np.zeros((n, self.n_classes))
        Y[np.arange(n), y] = 1.0
        cw = np.ones(self.n_classes) if self.class_weight is None else self.class_weight
        b1, b2, eps = 0.9, 0.999, 1e-8
        for _ in range(self.epochs):                      # 固定 epoch 数, 无早停
            perm = self._rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                Xb, Yb, wb = X[idx], Y[idx], cw[y[idx]]
                wb = wb / wb.mean()                       # 权重均值归一, 不改批量语义
                # 前向
                Z1, Z2 = self._forward(self.params, Xb)
                P = self._softmax(Z2)
                # 反向(CE 对 softmax 的梯度; 类权重按样本缩放)
                dZ2 = (P - Yb) * wb[:, None] / len(idx)
                H = np.maximum(Z1, 0.0)
                gW2 = H.T @ dZ2 + self.wd * self.params["W2"]     # L2 并入梯度
                gb2 = dZ2.sum(axis=0)
                dH = dZ2 @ self.params["W2"].T
                dZ1 = dH * (Z1 > 0.0)
                gW1 = Xb.T @ dZ1 + self.wd * self.params["W1"]
                gb1 = dZ1.sum(axis=0)
                # Adam
                self._t += 1
                for k, g in (("W1", gW1), ("b1", gb1), ("W2", gW2), ("b2", gb2)):
                    self._m[k] = b1 * self._m[k] + (1 - b1) * g
                    self._v[k] = b2 * self._v[k] + (1 - b2) * (g * g)
                    mhat = self._m[k] / (1 - b1 ** self._t)
                    vhat = self._v[k] / (1 - b2 ** self._t)
                    self.params[k] -= self.lr * mhat / (np.sqrt(vhat) + eps)
        return self

    # ---- 推理 -------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        _, Z2 = self._forward(self.params, X)
        return self._softmax(Z2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1).astype(np.int64)



def make_probe(model_name: str, n_in: int, n_classes: int, seed: int,
               mlp_cfg: dict, logistic_cfg: dict):
    """工厂: 按冻结配置构建探针;未知名直接抛错(不做静默替换)。"""
    if model_name == "logistic":
        return LogisticProbe(n_classes=n_classes, seed=seed,
                             C=float(logistic_cfg["C"]),
                             class_weight=logistic_cfg["class_weight"],
                             max_iter=int(logistic_cfg["max_iter"]))
    if model_name == "mlp":
        return NumpyMLP(n_in=n_in, n_classes=n_classes, seed=seed,
                        hidden=int(mlp_cfg["hidden_units"]),
                        lr=float(mlp_cfg["lr"]),
                        weight_decay=float(mlp_cfg["weight_decay"]),
                        batch_size=int(mlp_cfg["batch_size"]),
                        epochs=int(mlp_cfg["epochs"]))
    raise ValueError(f"未知模型名: {model_name}")
