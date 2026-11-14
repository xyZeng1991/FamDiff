# fgfr2_model/triple_dataset_v4b1.py
#
# STATUS (v4_b1, 2026-10-04)
# works: 本文件 = triple_dataset.py（v2 版）的 B1 修改版：负池加载/三元组包装
#   部分与 v2 逐行一致（经 v1 134k + v2 129k/134k 三代实证）；B1 新增 =
#   FamilyAnnotationTable（anno_master.csv → protein_filename → family_idx 映射）
#   + __getitem__ 附加 data.family_idx（int）
# known issues: 家族标注 join 键 = protein_filename（anno_master 全 166500 行
#   唯一，G5 冻结断言）；LMDB 有 17587 空洞、key 位置序 ≠ slot 序——**本表不做
#   任何 range/位置假设**，只按文件名字符串 join。查不到映射（含 ambiguous
#   574 / no_mapping 261 / 文件名不在表）→ unknown(7)，不抛错、计数暴露
# unverified assumptions: anno_master.csv 覆盖主库全部 train/test 条目
#   （开训前由 check_fgfr_train_support.py 门禁核实）
#
# 用途：三元组训练数据集（P2 方案 §3.1-§3.2 修正案；B1 版 = v2 + 显式家族标签）。
#   每个训练样本 = (配体, 正口袋 e+, 负口袋 e-, 家族标签)：
#     - 正口袋：主训练 lmdb（166500 条，FGFR 已剔除）样本自身口袋；
#     - 负口袋：从负口袋池（FGFR1/3/4）按困难负样本加权采样——FGFR1 权重 ×2
#       （与 FGFR2 同源性最高，P2 方案 §3.2，2026-08-31 定稿）；
#     - 家族标签（v4_b1 新增）：样本自身口袋的家族 idx（anno_master.csv 按
#       protein_filename join；fgfr1=0/fgfr2=1/fgfr3=2/fgfr4=3/other_rtk=4/
#       non_rtk_kinase=5/non_kinase=6/unknown=7），喂模型 family_emb。
#
#   负口袋池：lmdb（路径 env NEG_LMDB_PATH 或 ctor 参数），条目 schema 与主库
#   一致（ProteinLigandData.to_dict() 的 protein_* 字段）；家族标签来自
#   neg_labels.json（{"0": "F1" | "F3" | "F4", ...}）。
#   蛋白侧字段小，整池（~千条）在每个 worker 内惰性预取到内存。
#
#   防御性截断：负侧蛋白原子数 > cap 时截断到 cap（默认 3500，与 Pocket2Mol
#   约定 P2MOL_MAX_PROT_ATOMS 一致；TargetDiff 主库无 cap，此处仅防 OOM）。
#
#   泄漏边界（P2 §3.1）：FGFR2 全家族维持剔除（主库保证）；回注条目（未来由
#   P2 数据任务写入主库并带 `member` 属性）采样负口袋时自动排除同家族成员，
#   实现"e+ = 自身口袋, e- = 其余家族成员"。

import csv
import json
import os
import pickle

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset

from fgfr2_model import ensure_vendor_on_path

ensure_vendor_on_path()

from utils.transforms import FeaturizeProteinAtom  # noqa: E402  (vendor, 薄封装复用)

from fgfr2_model.contrastive_model_v4b1 import (  # noqa: E402  (家族 idx 单一真源)
    UNKNOWN_FAMILY_IDX,
    family_idx_to_name,
    family_label_to_idx,
)

# collate 后需要 follow_batch 的负口袋字段名（产生 batch.neg_protein_element_batch）
NEG_FOLLOW_BATCH = ("neg_protein_element",)

# 负侧蛋白原子数防御性 cap：env 覆盖 > config 覆盖 > 默认 3500
DEFAULT_MAX_NEG_PROT_ATOMS = 3500

# 进程内负口袋池缓存（key: lmdb 路径 + cap），persistent_workers 下跨 epoch 复用
_POOL_CACHE = {}


class _NegProteinShim(object):
    """鸭子类型 shim：让 vendor FeaturizeProteinAtom 直接作用于负口袋字段。"""

    pass


_FEATURIZER = FeaturizeProteinAtom()


def _featurize_neg_protein(element, atom_to_aa_type, is_backbone):
    """复用 vendor FeaturizeProteinAtom（utils/transforms.py:115）做负蛋白侧特征。

    输入为 torch 张量；返回 (N, feature_dim) 与主库 protein_atom_feature 同维。
    """
    shim = _NegProteinShim()
    shim.protein_element = element
    shim.protein_atom_to_aa_type = atom_to_aa_type
    shim.protein_is_backbone = is_backbone
    return _FEATURIZER(shim).protein_atom_feature


def _to_numpy_array(v):
    if isinstance(v, torch.Tensor):
        return v.cpu().numpy()
    return np.asarray(v)


def _extract_protein_fields(entry):
    """从 lmdb 条目 dict 提取蛋白侧四字段（兼容带/不带 protein_ 前缀两种 schema）。"""
    def pick(name):
        if "protein_" + name in entry:
            return entry["protein_" + name]
        if name in entry:
            return entry[name]
        raise KeyError(f"负口袋 lmdb 条目缺少字段: {name} / protein_{name}")

    return {
        "element": _to_numpy_array(pick("element")).astype(np.int64),
        "pos": _to_numpy_array(pick("pos")).astype(np.float32),
        "atom_to_aa_type": _to_numpy_array(pick("atom_to_aa_type")).astype(np.int64),
        "is_backbone": _to_numpy_array(pick("is_backbone")).astype(bool),
    }


def load_neg_pool(neg_lmdb_path, max_prot_atoms=None):
    """读取负口袋 lmdb → list[dict]（torch 张量），带进程内缓存。

    条目数 ~千级、仅蛋白侧字段，整池驻留内存可行（~几十 MB/worker）。
    """
    if max_prot_atoms is None:
        max_prot_atoms = int(os.environ.get("P2MOL_MAX_PROT_ATOMS",
                                            DEFAULT_MAX_NEG_PROT_ATOMS))
    cache_key = (str(neg_lmdb_path), int(max_prot_atoms))
    if cache_key in _POOL_CACHE:
        return _POOL_CACHE[cache_key]

    db = lmdb.open(
        str(neg_lmdb_path),
        map_size=10 * (1024 ** 3),
        create=False,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
    )
    pool = []
    with db.begin() as txn:
        keys = sorted(txn.cursor().iternext(values=False),
                      key=lambda b: int(b))
        for key in keys:
            entry = pickle.loads(txn.get(key))
            fields = _extract_protein_fields(entry)
            n = len(fields["element"])
            assert n > 0 and fields["pos"].shape[0] == n
            # 防御性截断（仅负侧；主库无 cap，见文件头注释）
            if n > max_prot_atoms:
                n = max_prot_atoms
                fields = {k: v[:max_prot_atoms] for k, v in fields.items()}
            pool.append({
                "idx": int(key),
                "n": n,
                "element": torch.from_numpy(fields["element"][:n]),
                "pos": torch.from_numpy(fields["pos"][:n].copy()),
                "atom_to_aa_type": torch.from_numpy(fields["atom_to_aa_type"][:n]),
                "is_backbone": torch.from_numpy(fields["is_backbone"][:n]),
            })
    db.close()
    _POOL_CACHE[cache_key] = pool
    return pool


# ======================================================================
# B1 家族标注表（v4_b1 新增）
# ======================================================================

# anno_master 列名候选（G5 冻结 schema 权威名在前；slot 列别名兼容）
_ANNO_FAMILY_COLS = ("family_label", "family", "family_name")
_ANNO_SLOT_COLS = ("idx", "slot", "pocket_idx")


class FamilyAnnotationTable:
    """anno_master.csv → {protein_filename: family_idx}（B1 家族条件单一数据源）。

    schema（G5 D0-D1 冻结，join_anno_p2.py 写出）：列含 idx(slot) /
    protein_filename / family_label / mapping_status / in_pose_split 等；家族值
    FGFR1-4 / other_rtk / non_rtk_kinase / non_kinase，ambiguous 与 no_mapping
    行 family_label 为空 → unknown(7)。

    解析契约（对齐 G5 export_lmdb_index_map 的"枚举真实键、禁 range 假设"）：
      - join 键 = protein_filename 字符串精确匹配（不做路径/大小写归一——
        anno 与 LMDB 条目同源于 index.pkl，字符串逐字一致）；
      - ambiguous / no_mapping / 未知名 → unknown(7)，计数进 stats（不抛错）；
      - protein_filename 重复行保留首见并计数（G5 断言唯一，重复即数据异常）；
      - 同时暴露 slot→family_idx 侧表（check_fgfr_train_support 门禁复用）。

    stats 字段：n_rows / n_unique_filenames / n_duplicated_filenames /
    n_null_filename / family_counts{idx: n}（含 unknown 桶）/ 未知标签样本计数。
    """

    def __init__(self, anno_csv):
        self.path = str(anno_csv)
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"anno_csv 不存在: {self.path}（B1 家族条件必需——config.condition."
                f"anno_csv 或 env FGFR2_ANNO_CSV 指向 G5 冻结 anno_master.csv）")
        self.stats = {
            "n_rows": 0, "n_unique_filenames": 0, "n_duplicated_filenames": 0,
            "n_null_filename": 0, "n_unknown_label_rows": 0, "n_ambiguous_rows": 0,
            "unknown_label_values": {},
        }
        self.family = {}     # protein_filename(str) -> family_idx(int)
        self.slot_family = {}  # idx(slot int) -> family_idx(int)（门禁/调试侧表）
        fam_col = None
        slot_col = None
        with open(self.path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            fam_col = next((c for c in _ANNO_FAMILY_COLS if c in cols), None)
            slot_col = next((c for c in _ANNO_SLOT_COLS if c in cols), None)
            if "protein_filename" not in cols:
                raise ValueError(
                    f"anno_csv 缺 join 键列 protein_filename（实际列: {cols}）: {self.path}")
            if fam_col is None:
                raise ValueError(
                    f"anno_csv 缺家族列（候选 {list(_ANNO_FAMILY_COLS)}，实际列: {cols}）: {self.path}")
            for row in reader:
                self.stats["n_rows"] += 1
                fn = (row.get("protein_filename") or "").strip()
                label = row.get(fam_col) or ""
                fam_idx = family_label_to_idx(label)
                if fam_idx == UNKNOWN_FAMILY_IDX and str(label).strip():
                    key = str(label).strip()
                    if key.lower() in ("ambiguous", "no_mapping", "unknown",
                                       "nan", "none", "na"):
                        # G5 冻结的映射状态哨兵（574 ambiguous + 261 no_mapping）：
                        # 预期内的 unknown 来源，单独计数
                        self.stats["n_ambiguous_rows"] += 1
                    else:
                        # 不认识的标签 = 数据异常信号，计数暴露（兜底仍 unknown，不抛错）
                        self.stats["unknown_label_values"][key] = \
                            self.stats["unknown_label_values"].get(key, 0) + 1
                if fam_idx == UNKNOWN_FAMILY_IDX:
                    self.stats["n_unknown_label_rows"] += 1
                if slot_col is not None and row.get(slot_col) not in (None, ""):
                    try:
                        self.slot_family[int(str(row[slot_col]).strip())] = fam_idx
                    except ValueError:
                        pass
                if not fn:
                    self.stats["n_null_filename"] += 1
                    continue
                if fn in self.family:
                    self.stats["n_duplicated_filenames"] += 1
                    continue
                self.family[fn] = fam_idx
        self.stats["n_unique_filenames"] = len(self.family)
        fam_counts = {}
        for v in self.family.values():
            fam_counts[v] = fam_counts.get(v, 0) + 1
        self.stats["family_counts"] = fam_counts

    def lookup(self, protein_filename):
        """protein_filename → family_idx；None/空/查不到 → unknown(7)。"""
        if not protein_filename:
            return UNKNOWN_FAMILY_IDX
        return self.family.get(str(protein_filename), UNKNOWN_FAMILY_IDX)

    def summary_line(self):
        """一行摘要（训练日志/门禁打印用）。"""
        counts = ", ".join(
            f"{family_idx_to_name(k)}={v}" for k, v in sorted(self.stats["family_counts"].items()))
        return (f"FamilyAnnotationTable[{self.path}]: rows={self.stats['n_rows']} "
                f"unique_fn={self.stats['n_unique_filenames']} "
                f"dup={self.stats['n_duplicated_filenames']} "
                f"unknown_rows={self.stats['n_unknown_label_rows']} | {counts}")


class TriplePocketDataset(Dataset):
    """主数据集包装器：附加采样负口袋 + 家族标签（P2 方案 §3.2；B1 = v2 + family）。

    Parameters
    ----------
    base_dataset : Dataset
        已套 vendor transform 的主库数据集（get_dataset(...)[subsets['train']]）。
    neg_lmdb_path : str, optional
        负口袋 lmdb 路径；None → env NEG_LMDB_PATH（config 与 env 双通道，二选一）。
    neg_labels_path : str
        neg_labels.json（idx → 'F1'/'F3'/'F4'）路径。
    neg_weight : dict
        家族标签采样权重，如 {'F1': 2.0}（困难负样本加权，其余默认 1.0）。
    exclude_same_member : bool
        回注条目（data.member 存在时）排除同家族负口袋（P2 §3.2）。
    seed : int, optional
        采样 RNG 基础种子；多 worker 时自动加 worker_id 去相关。
    anno_csv : str, optional（v4_b1 新增）
        anno_master.csv 路径（B1 家族条件数据源）；None → env FGFR2_ANNO_CSV；
        两者皆空 → 全部样本 family_idx=unknown(7) 并打印 WARNING（显式缺省=
        v2 行为，不静默假装有标注）。提供但文件缺失 → ctor 即抛 FileNotFoundError。

    __getitem__ 返回 ProteinLigandData + 附加字段：
        neg_protein_element / neg_protein_pos / neg_protein_atom_to_aa_type
        / neg_protein_is_backbone / neg_protein_atom_feature（vendor 同构特征）
        / neg_member（str 家族标签）/ neg_id（池内索引）
        / family_idx（int，v4_b1 新增——正口袋家族，喂 family_emb）
    """

    def __init__(self, base_dataset, neg_lmdb_path=None, neg_labels_path="neg_labels.json",
                 neg_weight=None, max_prot_atoms=None, exclude_same_member=True, seed=None,
                 anno_csv=None):
        super().__init__()
        self.base_dataset = base_dataset
        if neg_lmdb_path is None:
            neg_lmdb_path = os.environ.get("NEG_LMDB_PATH")
        if not neg_lmdb_path:
            raise ValueError(
                "负口袋 lmdb 路径未提供：请设置 ctor 参数 neg_lmdb_path 或环境变量 NEG_LMDB_PATH")
        self.neg_lmdb_path = str(neg_lmdb_path)
        self.neg_labels_path = str(neg_labels_path)
        self.neg_weight = dict(neg_weight or {})
        self.max_prot_atoms = max_prot_atoms
        self.exclude_same_member = exclude_same_member
        self.seed = seed

        # ---- v4_b1：家族标注表（ctor 即建——166k 行 ~1s，fail-fast 优于 worker 内炸） ----
        if anno_csv is None:
            anno_csv = os.environ.get("FGFR2_ANNO_CSV")
        self.anno_csv = anno_csv
        self._anno = None
        self._family_stats = {
            "n_samples": 0, "n_hit": 0, "n_miss_no_table": 0,
            "n_miss_no_filename": 0, "n_miss_not_in_table": 0,
            "family_counts": {},
        }
        if self.anno_csv:
            self._anno = FamilyAnnotationTable(self.anno_csv)   # 缺文件 → 硬失败
        else:
            print("[TriplePocketDataset] WARNING: anno_csv 未提供（ctor 参数 / env "
                  "FGFR2_ANNO_CSV）——family_idx 全部 unknown(7)，B1 家族条件退化为 "
                  "v2 行为（默认缺省不破坏原路径；正式 B1 训练必须提供）")

        # 家族标签：neg_labels.json 优先，缺失时退化为均匀采样（无加权/无排除）
        self._labels = None
        self._p = None
        self._pool = None
        self._rng = None

    # ---- lazy initialization（worker 进程内首次使用时执行） ----

    def _lazy_init(self):
        if self._pool is not None:
            return
        self._pool = load_neg_pool(self.neg_lmdb_path, self.max_prot_atoms)
        n = len(self._pool)
        if n == 0:
            raise RuntimeError(f"负口袋池为空: {self.neg_lmdb_path}")

        labels = [""] * n
        wants_weights = bool(self.neg_weight) and any(
            w != 1.0 for w in self.neg_weight.values())
        if os.path.exists(self.neg_labels_path):
            with open(self.neg_labels_path, "r") as f:
                raw = json.load(f)
            for k, v in raw.items():
                i = int(k)
                if 0 <= i < n:
                    labels[i] = str(v)
        elif wants_weights:
            # v2 起硬失败：v1/09-02 两代 run 因标签文件缺失被静默降级为均匀采样
            raise FileNotFoundError(
                f"neg_labels 文件不存在但 neg_weight 非空（F1×2 加权需家族标签）: "
                f"{self.neg_labels_path}——请修 config.condition.neg_labels 指向真实路径")
        else:
            print(f"[TriplePocketDataset] WARNING: {self.neg_labels_path} 不存在，"
                  f"退化为均匀采样（未请求加权）")
        self._labels = np.asarray(labels)

        # 困难负样本加权（P2 §3.2）：FGFR1 ×2 等——预计算 p 向量
        w = np.array([self.neg_weight.get(lab, 1.0) for lab in self._labels],
                     dtype=np.float64)
        w[~np.isfinite(w) | (w < 0)] = 1.0
        self._p = w / w.sum()

        # worker 去相关种子
        info = torch.utils.data.get_worker_info()
        worker_id = info.id if info is not None else 0
        base_seed = self.seed if self.seed is not None else 0
        self._rng = np.random.default_rng(base_seed + 1009 * worker_id)

    def _sample_neg_index(self, exclude_member=None):
        """按 p 向量采样负口袋索引；回注条目排除同家族成员。"""
        p = self._p
        if exclude_member and self.exclude_same_member:
            keep = self._labels != exclude_member
            if keep.any() and not keep.all():
                p = p * keep
                p = p / p.sum()
        return int(self._rng.choice(len(p), p=p))

    # ---- v4_b1：家族标签附加（独立方法便于 CPU 单测，不触发负池 lazy init） ----

    def _attach_family(self, data):
        """data.family_idx = 正口袋家族 idx（查不到 → unknown，计数暴露不抛错）。"""
        fam_idx = UNKNOWN_FAMILY_IDX
        fn = getattr(data, "protein_filename", None)
        if self._anno is None:
            self._family_stats["n_miss_no_table"] += 1
        elif not fn:
            self._family_stats["n_miss_no_filename"] += 1
        elif str(fn) in self._anno.family:
            fam_idx = self._anno.family[str(fn)]
            self._family_stats["n_hit"] += 1
        else:
            self._family_stats["n_miss_not_in_table"] += 1
        self._family_stats["n_samples"] += 1
        counts = self._family_stats["family_counts"]
        counts[fam_idx] = counts.get(fam_idx, 0) + 1
        data.family_idx = int(fam_idx)
        return data

    def family_stats(self):
        """家族标签附加统计快照（训练脚本周期日志用；counter 字典浅拷贝）。"""
        snap = {k: v for k, v in self._family_stats.items() if k != "family_counts"}
        snap["family_counts"] = {family_idx_to_name(k): v
                                 for k, v in sorted(self._family_stats["family_counts"].items())}
        return snap

    # ---- Dataset API ----

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        self._lazy_init()
        data = self.base_dataset[idx]

        # 回注条目带自身家族标签（P2 数据任务负责写入）；主库现状（FGFR 已剔除）无此字段
        member = getattr(data, "member", None)
        j = self._sample_neg_index(exclude_member=member)
        entry = self._pool[j]
        label = self._labels[j]

        data.neg_protein_element = entry["element"]
        data.neg_protein_pos = entry["pos"]
        data.neg_protein_atom_to_aa_type = entry["atom_to_aa_type"]
        data.neg_protein_is_backbone = entry["is_backbone"]
        data.neg_protein_atom_feature = _featurize_neg_protein(
            entry["element"], entry["atom_to_aa_type"], entry["is_backbone"])
        data.neg_member = str(label)
        data.neg_id = entry["idx"]
        data = self._attach_family(data)   # v4_b1：正口袋家族 idx（B1 条件单一来源）
        return data
