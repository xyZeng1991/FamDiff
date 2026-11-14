# fgfr2_model/__init__.py
#
# 用途：FGFR2 P2 阶段己方模型包——训练侧家族对比条件编码（主创新）。
#       对应 P2 技术方案（2026-08-30 冻结）§3（三元组/回注边界/L_neg 定义）
#       与 §4（架构：口袋 encoder → c = MLP([e+; e-]) → 条件注入去噪网络）。
#
# 引用 baselines/targetdiff/ 下的 vendor 代码，不复制、不修改 vendor 文件。
#
# 本文件只做 sys.path 引导（vendor 根目录 + 项目根目录），保持轻量：
# `import fgfr2_model` 不触发 torch/lmdb/rdkit 等重依赖加载。
#
# 环境变量：
#   FGFR2_VENDOR_ROOT  — 覆盖 vendor TargetDiff 根目录（默认 <项目根>/baselines/targetdiff）

import os
import sys
from pathlib import Path

__version__ = "0.1.0"

_ENSURE_LOCK = {"done": False}


def project_root() -> Path:
    """包目录（fgfr2_model/ 自身）。"""
    return Path(__file__).resolve().parents[1]


def vendor_root() -> Path:
    """vendor TargetDiff 根目录（env FGFR2_VENDOR_ROOT 可覆盖）。"""
    override = os.environ.get("FGFR2_VENDOR_ROOT")
    if override:
        return Path(override)
    return project_root().parent / "baselines" / "targetdiff"


def ensure_vendor_on_path() -> Path:
    """把 vendor 根目录与项目根目录插入 sys.path（幂等）。

    vendor 代码内部使用顶层绝对导入（如 `from models.egnn import EGNN`、
    `import utils.misc`），因此必须在导入任何 fgfr2_model 子模块之前把
    baselines/targetdiff/ 放进 sys.path。返回 vendor 根路径。
    """
    if _ENSURE_LOCK["done"]:
        return vendor_root()
    for p in (str(vendor_root()), str(project_root())):
        if p not in sys.path:
            sys.path.insert(0, p)
    _ENSURE_LOCK["done"] = True
    return vendor_root()
