# -*- coding: utf-8 -*-
"""G5 探针管线 · 输入加载与完整性断言。

适配冻结产物实测 schema(D0-D1 freeze 2026-09-22):
  旁列 = anno_master.csv 或 D2 sidecar.csv: 核心列 idx, protein_filename, uniprot,
         family_label, cluster_id(§A7 其余列如 source_pdb/rec_chain/n_atoms_* 存在即透传,
         缺失不阻断, 探针不消费); src_pdb 与 source_pdb 两种命名均接受。
  split  = split_<seed>.csv: 主键为 protein_filename 或 pocket_idx(两者之一),
         侧列名为 split 或 side, 值 train/test; family_label/cluster_id 必含。
  向量   = float32 (N,256) .npy, 行序 = 旁列 idx 升序(修订1 .npy 镜像)。

任务口径(修订5):
  T1p(R5-1 三分类) = {other_rtk, non_rtk_kinase, non_kinase}, FGFR 结构性退出(R5-4);
  T2p/T3p(R5-2/R5-3)在方案层裁定前为显式阻断(BlockedTaskError), 绝不静默降级;
  原 T1/T2/T3(方案 §5 原口径)保留代码路径作预注册记录。

红线断言(方案 §4 / 冻结文档 §C2):同 cluster 同侧、同 UniProt 同侧、
cluster/family 标注两侧一致。违反即抛 SplitIntegrityError, 绝不静默降级。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

VECTOR_DIM = 256

VECTORS_NAME = "vectors.npy"
SIDECAR_NAME = "vectors_meta.csv"          # 兼容名; 实测冻结旁列为 anno_master.csv / sidecar.csv
DESCRIPTORS_NAME = "descriptors.csv"
SPLIT_TEMPLATE = "split_{seed}.csv"

# 旁列核心列(缺一不可); 其余 §A7 列可选
SIDECAR_CORE_COLS = ("idx", "protein_filename", "uniprot", "family_label", "cluster_id")
SIDECAR_OPTIONAL_COLS = ("src_pdb", "source_pdb", "rec_chain", "n_atoms_raw", "n_atoms_used",
                         "mapping_source", "mapping_status", "chain_match", "in_pose_split")
DESCRIPTOR_COLS = ("idx", "volume_A3", "hydrophobic_sasa_A2", "net_charge",
                   "pid_FGFR1", "pid_FGFR2", "pid_FGFR3", "pid_FGFR4")
AMBIGUOUS_TOKENS = {"ambiguous", "ambiguous_mapping", "unmapped", "unmapped_mapping",
                    "na", "nan", "none", ""}

# 原方案 §5 三类(预注册原口径, 保留作记录)
T1_GROUPS = ("FGFR", "other_kinase", "non_kinase")
FGFR_FAMILIES = ("FGFR1", "FGFR2", "FGFR3", "FGFR4")
# R5-1 T1p 三分类(family_table 既有标签)
T1P_GROUPS = ("other_rtk", "non_rtk_kinase", "non_kinase")
# 修订6: R6-1 T2pb(T2'')二分类; R6-3 T3pb 描述子仅 3 维理化列(pid 不用)
T2PB_GROUPS = ("TK", "ST_KINASE")
T3PB_COLS = ("volume_A3", "hydrophobic_sasa_A2", "net_charge")
T2PB_LABEL_COL_CANDIDATES = ("t2_class", "t2p_class", "t2_label", "t2p_label", "label", "class")


class SplitIntegrityError(ValueError):
    """split 泄漏红线或契约被违反。"""


class BlockedTaskError(RuntimeError):
    """任务被协议状态阻断(如 T2p/T3p 等方案层裁定), 不允许静默替代。"""


def _require_cols(df, cols, what, optional=()):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SplitIntegrityError(f"{what} 缺少必需列: {missing}; 实际列: {list(df.columns)}")
    gone = [c for c in optional if c not in df.columns]
    if gone:
        attrs = set(df.attrs.get("missing_optional_cols", [])) | set(gone)
        df.attrs["missing_optional_cols"] = sorted(attrs)


def load_vectors(vectors_path, sidecar_path, annotate_from=None):
    """读向量与旁列; 校验形状/唯一性/标注完整性。返回 (X, meta[index=向量行号])。

    实测产物契约(2026-09-22 正式运行前诊断冻结):
      * idx = LMDB slot 号(0..184086 带洞), 三方(sidecar/anno_master/descriptors)
        集合完全一致, 唯一即可, 不要求连续;
      * 向量第 k 行 <-> sidecar 文件第 k 行(D2 同序写出), meta.index=文件行号;
      * split/t2_labels 一律经 protein_filename join(与行序无关);
      * descriptors 以自身 idx(slot)为索引定位, feature_matrix 用 meta 的 slot 值。
    annotate_from: 当 sidecar 标注列(uniprot/family_label/cluster_id)整列缺失/全空时,
      从冻结 anno_master.csv 按 idx 一对一注入这三列(实测 D2 sidecar 未 join 标注)。
    """
    X = np.load(vectors_path)
    if X.ndim != 2:
        raise SplitIntegrityError(f"向量文件应为 2 维, 实际 shape={X.shape} ({vectors_path})")
    # 维度泛化(G5=256 / G5b P2M=512): 具体维度由下游 expected_vec_dim 断言把关
    if X.shape[1] < 1:
        raise SplitIntegrityError(f"向量维度非法: {X.shape[1]}")
    if not bool(np.isfinite(X).all()):
        raise SplitIntegrityError(f"向量含非有限值(NaN/Inf): {vectors_path}")
    X = np.ascontiguousarray(X.astype(np.float32))

    meta = pd.read_csv(sidecar_path)
    _require_cols(meta, ("idx", "protein_filename"),
                  os.path.basename(str(sidecar_path)),
                  optional=SIDECAR_CORE_COLS[2:] + SIDECAR_OPTIONAL_COLS)
    meta["idx"] = meta["idx"].astype(np.int64)
    if meta["idx"].duplicated().any():
        raise SplitIntegrityError("旁列 idx(slot)有重复, 无法作全局主键")
    if len(meta) != X.shape[0]:
        raise SplitIntegrityError(f"向量行数 {X.shape[0]} != 旁列行数 {len(meta)}")
    if meta["protein_filename"].duplicated().any():
        raise SplitIntegrityError("旁列 protein_filename 有重复, 无法与 split 唯一 join")

    labcols = ["uniprot", "family_label", "cluster_id"]
    missing_lab = [c for c in labcols if c not in meta.columns]
    empty_lab = [c for c in labcols
                 if c in meta.columns and meta[c].isna().all()]
    to_inject = sorted(set(missing_lab) | set(empty_lab))
    meta.attrs["annotation_injected"] = False
    if to_inject:
        if not annotate_from:
            raise SplitIntegrityError(
                f"sidecar 标注列缺失/全空: {to_inject}; 且未提供 annotate_from"
                f"(冻结 anno_master.csv)—— 拒绝在无标注下运行")
        anno = pd.read_csv(annotate_from)
        _require_cols(anno, ["idx"] + labcols, os.path.basename(str(annotate_from)))
        anno["idx"] = anno["idx"].astype(np.int64)
        if anno["idx"].duplicated().any():
            raise SplitIntegrityError("anno_master idx 有重复")
        if set(meta["idx"]) != set(anno["idx"]):
            raise SplitIntegrityError(
                f"sidecar.idx 与 anno_master.idx 集合不一致"
                f"(差 {len(set(meta['idx']) ^ set(anno['idx']))} 个 slot)")
        inj = anno.set_index("idx")[labcols]
        for c in to_inject:
            meta[c] = meta["idx"].map(inj[c])
        meta.attrs["annotation_injected"] = True
        meta.attrs["annotation_from"] = str(annotate_from)
        meta.attrs["annotation_injected_cols"] = to_inject
    # 注入后仍可能残留空标注行 = anno_master 的无映射口袋(870 排除行, 不在冻结 split 内)。
    # 把关放在 assert_split_integrity: split 引用的行标注必须完整; 全表空值只计数报告。
    notes = {"annotation_injected": bool(to_inject),
             "annotation_from": str(annotate_from) if to_inject else None,
             "injected_cols": to_inject,
             "remaining_empty_labels": {c: int(meta[c].isna().sum()) for c in labcols}}
    # meta.index = 向量行号(文件行序); idx 作为普通列保留(slot 号)
    meta = meta.reset_index(drop=True)
    return X, meta, notes


def load_descriptors(path, required_cols=None, column_map=None):
    """读描述子表。column_map: {规范列名: 交付实际列名}(实测 D2 交付
    volume_05grid_A3/sasa_C_A2/net_charge_e), 读取后重命名为规范名。
    required_cols: 必须存在且有限的列(默认 T3 原口径 7 列; T3pb 只需 3 维理化列)。"""
    df = pd.read_csv(path)
    if column_map:
        df = df.rename(columns={v: k for k, v in column_map.items() if v in df.columns})
    cols = required_cols or DESCRIPTOR_COLS
    _require_cols(df, cols, os.path.basename(str(path)))
    df["idx"] = df["idx"].astype(np.int64)
    if df["idx"].duplicated().any():
        raise SplitIntegrityError(f"{path} idx 有重复")
    for c in cols:
        if c == "idx":
            continue
        if not np.isfinite(df[c].to_numpy(dtype=np.float64)).all():
            raise SplitIntegrityError(f"{path} 列 {c} 含非有限值(NaN/Inf)")
    return df.set_index("idx", drop=False).sort_index()


def normalize_split(df, what="split") -> pd.DataFrame:
    """把冻结 split 归一为 [join_key, cluster_id, family_label, side]。
    join_key = pocket_idx 或 protein_filename; 侧列 = side 或 split。"""
    if "pocket_idx" in df.columns:
        key = "pocket_idx"
    elif "protein_filename" in df.columns:
        key = "protein_filename"
    else:
        raise SplitIntegrityError(f"{what}: 需要 pocket_idx 或 protein_filename 主键列, 实际列: {list(df.columns)}")
    if "side" in df.columns:
        side_col = "side"
    elif "split" in df.columns:
        side_col = "split"
    else:
        raise SplitIntegrityError(f"{what}: 需要 side 或 split 侧列, 实际列: {list(df.columns)}")
    out = df.rename(columns={side_col: "side"})[[key, "cluster_id", "family_label", "side"]].copy()
    if key == "pocket_idx":
        out[key] = out[key].astype(np.int64)
    else:
        out[key] = out[key].astype(str)
    if out[key].duplicated().any():
        raise SplitIntegrityError(f"{what}: join 键有重复(一个口袋只能出现一次)")
    bad = set(out["side"].astype(str)) - {"train", "test"}
    if bad:
        raise SplitIntegrityError(f"{what}: side 列含非法值: {sorted(bad)}")
    return out


def load_split(path) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"split 文件不存在: {path}")
    return normalize_split(pd.read_csv(path), what=os.path.basename(str(path)))


def map_family_group(label):
    """原方案 §5 口径: family_label -> T1 三类组。ambiguous 返回 None。
    顺序: FGFR1-4 -> non_kinase -> (rtk|kinase) -> other_kinase; 未知名抛错。"""
    lab = str(label).strip().lower()
    if lab in AMBIGUOUS_TOKENS:
        return None
    for fam in FGFR_FAMILIES:
        if fam.lower() in lab:
            return "FGFR"
    if "non_kinase" in lab or "nonkinase" in lab or "non-kinase" in lab:
        return "non_kinase"
    if "kinase" in lab or "rtk" in lab:
        return "other_kinase"
    raise SplitIntegrityError(f"无法识别的 family_label={label!r}(不在冻结分类表口径内, 拒绝猜测)")


def map_fgfr_family(label):
    """family_label -> FGFR1/2/3/4;非 FGFR 或 ambiguous 返回 None。"""
    lab = str(label).strip().lower()
    if lab in AMBIGUOUS_TOKENS:
        return None
    for fam in FGFR_FAMILIES:
        if fam.lower() in lab:
            return fam
    return None


def map_label_t1p(label):
    """R5-1 口径: family_label 原样入 {other_rtk, non_rtk_kinase, non_kinase};
    FGFR* 与 ambiguous 返回 None(R5-4: FGFR 结构性退出, 不进 T1p);
    其他未知标签抛错(拒绝猜测)。"""
    lab = str(label).strip().lower()
    if lab in AMBIGUOUS_TOKENS:
        return None
    for fam in FGFR_FAMILIES:
        if fam.lower() in lab:
            return None
    if lab in T1P_GROUPS:
        return lab
    raise SplitIntegrityError(
        f"无法识别的 family_label={label!r}(R5-1 T1p 口径仅接受 {T1P_GROUPS})")


def map_label_t2pb(label):
    """修订6 R6-1 口径: t2_class 原样入 {TK, ST_KINASE}(大小写/空白归一);
    EXCLUDED = 两集之外实例, 按冻结表口径排除(返回 None);
    其他未知值 = 标签表完整性问题, 抛错(拒绝猜测)。"""
    lab = str(label).strip().upper()
    if lab in T2PB_GROUPS:
        return lab
    if lab in ("EXCLUDED", "EXCLUDE", "NA", "NAN", ""):
        return None
    raise SplitIntegrityError(
        f"无法识别的 t2_class={label!r}(修订6 R6-1 T2pb 口径仅接受 {T2PB_GROUPS} / EXCLUDED)")


def load_t2_labels(path):
    """读数据侧交付的 T2'' 标签表(R6-1: UniProt 到 {TK,ST_KINASE} 冻结映射 + 实例级 join)。
    列名容错: join 键列按 protein_filename / pocket_idx / idx 优先序探测;
    标签列按 T2PB_LABEL_COL_CANDIDATES 优先序探测(t2_class 为数据侧权威名)。
    返回 (key_col, DataFrame[key, t2_class 归一大写])。"""
    df = pd.read_csv(path)
    key = next((c for c in ("protein_filename", "pocket_idx", "idx") if c in df.columns), None)
    lab = next((c for c in T2PB_LABEL_COL_CANDIDATES if c in df.columns), None)
    if key is None or lab is None:
        raise SplitIntegrityError(
            f"{os.path.basename(str(path))}: 找不到 join 键列(protein_filename/pocket_idx/idx)"
            f"或标签列({T2PB_LABEL_COL_CANDIDATES}); 实际列: {list(df.columns)}")
    out = df[[key, lab]].copy()
    out.columns = ["join_key", "t2_class"]
    out["join_key"] = out["join_key"].astype(str)
    out["t2_class"] = out["t2_class"].astype(str).str.strip().str.upper()
    if out["join_key"].duplicated().any():
        raise SplitIntegrityError(f"{os.path.basename(str(path))}: join 键有重复")
    bad = sorted(set(out["t2_class"]) - set(T2PB_GROUPS) - {"EXCLUDED"})
    if bad:
        raise SplitIntegrityError(
            f"{os.path.basename(str(path))}: t2_class 含无法解释的值(前5): {bad[:5]}")
    return key, out


def _attach_t2_labels(s, t2_labels, meta):
    """把 T2'' 标签表按 join 键挂到 join 后的 split 上;缺实例即抛错(R6-1 实例级 join)。
    split 键与标签表键不一致时, 经旁列(protein_filename/idx)桥接。"""
    key, tab = t2_labels
    s = s.copy()
    if key not in s.columns:
        if key == "protein_filename" and "protein_filename" in meta.columns:
            s["protein_filename"] = meta.loc[s["row_id"], "protein_filename"].astype(str).to_numpy()
        elif key in ("idx", "pocket_idx"):
            s["idx"] = meta.loc[s["row_id"], "idx"].to_numpy()
            key = "idx"
        else:
            raise SplitIntegrityError(
                f"t2 标签表 join 键 {key!r} 不在 split 列中({list(s.columns)})且无法经旁列桥接")
    lut = dict(zip(tab["join_key"], tab["t2_class"]))
    vals = s[key].astype(str)
    hit = vals.isin(lut)
    if not hit.all():
        miss = vals[~hit].head(5).tolist()
        raise SplitIntegrityError(
            f"t2 标签表缺少 {int((~hit).sum())} 个 split 实例的标签(前5): {miss}")
    return s.assign(t2_class=vals.map(lut))


def _join_split_to_rows(meta, split) -> pd.DataFrame:
    """把归一化 split join 到旁列行, 产出 row_id 列(= 旁列 idx = 向量行号)。"""
    key = split.columns[0]
    if key == "pocket_idx":
        idx = split[key].to_numpy()
        if not np.isin(idx, meta.index.to_numpy()).all():
            miss = sorted(set(idx.tolist()) - set(meta.index.tolist()))[:5]
            raise SplitIntegrityError(f"split 引用旁列不存在的 pocket_idx(前5): {miss}")
        return split.assign(row_id=idx)
    lookup = {}
    for i, v in meta["protein_filename"].items():
        lookup[v] = i
    vals = split[key]
    hit = vals.isin(lookup)
    if not hit.all():
        miss = vals[~hit].head(5).tolist()
        raise SplitIntegrityError(f"split 引用旁列不存在的 protein_filename(前5): {miss}")
    return split.assign(row_id=[lookup[v] for v in vals])


def assert_split_integrity(meta, split) -> pd.DataFrame:
    """泄漏红线硬断言(方案 §4.1/§4.2, 冻结文档 §C2)。返回 join 后的 split。
    1) join 键必须都能在旁列找到;
    2) split 与旁列的 cluster_id / family_label 逐口袋一致(冻结产物一致性);
    3) 同一 cluster 全部口袋同侧;
    4) 同一 UniProt 全部口袋同侧(§4.2, 独立于 cluster 断言);
    5) train/test 的 cluster 集与 UniProt 集均不相交。
    """
    s = _join_split_to_rows(meta, split)
    for c in ("uniprot", "family_label", "cluster_id"):
        col = meta.loc[s["row_id"], c]
        bad = col.isna().to_numpy() | (col.astype(str).str.strip() == "").to_numpy()
        if bad.any():
            bad_rows = s.loc[bad, "row_id"].tolist()
            raise SplitIntegrityError(
                f"split 引用的口袋旁列标注 {c} 为空(前5行号): {bad_rows[:5]}")
    m_cl = meta.loc[s["row_id"], "cluster_id"].astype(str).to_numpy()
    if not (m_cl == s["cluster_id"].astype(str).to_numpy()).all():
        bad = s.loc[m_cl != s["cluster_id"].astype(str).to_numpy(), "row_id"].tolist()
        raise SplitIntegrityError(f"split.cluster_id 与旁列不一致的口袋(前10): {sorted(bad)[:10]}")
    m_fa = meta.loc[s["row_id"], "family_label"].astype(str).to_numpy()
    if not (m_fa == s["family_label"].astype(str).to_numpy()).all():
        bad = s.loc[m_fa != s["family_label"].astype(str).to_numpy(), "row_id"].tolist()
        raise SplitIntegrityError(f"split.family_label 与旁列不一致的口袋(前10): {sorted(bad)[:10]}")
    up_all = meta.loc[s["row_id"], "uniprot"].astype(str).to_numpy()
    for name, key_arr in (("cluster", s["cluster_id"].astype(str).to_numpy()),
                          ("UniProt", up_all)):
        tab = pd.DataFrame({"key": key_arr, "side": s["side"].to_numpy()})
        nside = tab.groupby("key")["side"].nunique()
        viol = nside[nside > 1]
        if len(viol):
            examples = {str(k): sorted(tab.loc[tab["key"] == k, "side"].tolist())
                        for k in viol.index[:5]}
            raise SplitIntegrityError(
                f"泄漏红线: 同一{name}出现在两侧(违反方案 §4.2/冻结文档 §C2): {examples}")
    tr = s[s["side"] == "train"]
    te = s[s["side"] == "test"]
    if len(tr) == 0 or len(te) == 0:
        raise SplitIntegrityError("split 的 train 或 test 侧为空")
    tr_pos = s["side"].to_numpy() == "train"
    for name, arr in (("cluster", s["cluster_id"].astype(str).to_numpy()),
                      ("uniprot", up_all)):
        inter = set(arr[tr_pos]) & set(arr[~tr_pos])
        if inter:
            raise SplitIntegrityError(f"train/test 的 {name} 集合相交(前5): {sorted(inter)[:5]}")
    return s


def split_violations(meta, split) -> List[str]:
    """返回违反红线的可读描述列表(仅供测试内省);空列表 = 合法。"""
    try:
        assert_split_integrity(meta, split)
        return []
    except SplitIntegrityError as e:
        return [str(e)]


@dataclass
class TaskDataset:
    """单个探针任务在单个种子下的就绪数据。"""
    task: str
    seed: int
    labels: Tuple[str, ...]
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    cluster_train: np.ndarray
    cluster_test: np.ndarray
    uniprot_train: np.ndarray
    uniprot_test: np.ndarray
    meta_train: pd.DataFrame
    meta_test: pd.DataFrame
    excluded: Dict[str, int] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.labels)


def _labels_to_int(y, labels):
    lut = {lab: i for i, lab in enumerate(labels)}
    return np.asarray([lut[v] for v in y], dtype=np.int64)


def build_task_dataset(task, X, meta, split, descriptors, seed, t2_labels=None,
                       expected_vec_dim=None):
    """按任务装配特征矩阵与标签(先断言完整性, 再按 §B3/R5/R6 排除)。
    T1/T1p/T2/T2pb/T4 用向量(G5=256 维; G5b P2M=512 维, 以所加载 vectors 实际
    维度为准, expected_vec_dim 显式传入防错接); T3 用原 7 维描述子;
    T3pb = 修订6 二分类 3 维理化描述子; T2p/T3p 保持阻断作记录。"""
    # (expected_vec_dim 的默认推导放在阻断检查之后, 见下)
    if task in ("T2p", "T3p"):
        raise BlockedTaskError(
            f"{task}(R5-2 四家族口径)已被修订6 R6-1 替代为 T2pb/T3pb(二分类), "
            f"原任务保持阻断作记录; R5-2 机械执行严格口径 0/4 HALT 证据见 "
            f"FGFR2/G5/D0_D1_freeze_addendum.md")
    if task not in ("T1", "T2", "T3", "T1p", "T2pb", "T3pb", "T4"):
        raise ValueError(f"未知任务: {task}")
    if task in ("T2pb", "T3pb") and t2_labels is None:
        raise BlockedTaskError(
            "T2pb/T3pb 等待数据侧交付 t2_class 标签表(修订6 R6-1: UniProt 到 "
            "{TK,ST_KINASE} 冻结映射 + 实例级 join, 冻结+sha256); 交付前不运行")
    if expected_vec_dim is None:
        expected_vec_dim = int(X.shape[1]) if X is not None else VECTOR_DIM
    s = assert_split_integrity(meta, split)
    excluded: Dict[str, int] = {}
    not_in_split = len(meta) - len(s)
    if not_in_split > 0:
        excluded["pockets_not_in_split"] = int(not_in_split)
    fam = meta.loc[s["row_id"], "family_label"].astype(str)

    if task in ("T1", "T1p", "T4"):
        mapper = map_family_group if task == "T1" else map_label_t1p
        groups = T1_GROUPS if task == "T1" else T1P_GROUPS
        mapped = fam.map(mapper)
        amb_mask = mapped.isna().to_numpy()
        if amb_mask.any():
            excluded["ambiguous_or_unmapped"] = int(amb_mask.sum())
            if task in ("T1p", "T4"):
                labs_low = fam[amb_mask].str.lower()
                n_fgfr = int(labs_low.str.startswith(("fgfr1", "fgfr2", "fgfr3", "fgfr4")).sum())
                excluded["fgfr_structurally_excluded_R5_4"] = n_fgfr
            s = s[~amb_mask]
        labels = [g for g in groups if (s["family_label"].map(mapper) == g).any()]
        y_of = lambda df: df["family_label"].map(mapper)
    elif task in ("T2pb", "T3pb"):
        # 修订6 R6-1: 标签表 EXCLUDED(两集之外)按冻结口径排除并计数; 缺 join 即抛错
        s = _attach_t2_labels(s, t2_labels, meta)
        mapped = s["t2_class"].map(map_label_t2pb)
        drop_mask = mapped.isna().to_numpy()
        if drop_mask.any():
            excluded["t2_excluded_not_in_two_sets_R6_1"] = int(drop_mask.sum())
            s = s[~drop_mask]
        labels = [g for g in T2PB_GROUPS if (s["t2_class"] == g).any()]
        y_of = lambda df: df["t2_class"]
    else:  # T2/T3: 仅 FGFR1-4(原口径)
        mapped = fam.map(map_fgfr_family)
        keep = mapped.notna().to_numpy()
        dropped = int((~keep).sum())
        if dropped:
            excluded["non_fgfr_dropped"] = dropped
        s = s[keep]
        labels = [f for f in FGFR_FAMILIES if (s["family_label"].map(map_fgfr_family) == f).any()]
        y_of = lambda df: df["family_label"].map(map_fgfr_family)

    if len(labels) < 2:
        raise SplitIntegrityError(f"{task} seed={seed}: 有效类别数 <2, 无法分类")

    def feature_matrix(sub):
        rows = sub["row_id"].to_numpy()
        # 修订6: T2pb 用 256 维向量; 仅 T3pb 用 3 维理化描述子(R6-3)
        if task in ("T1", "T1p", "T2", "T2pb", "T4"):
            return X[rows].copy()
        if descriptors is None:
            if task == "T3pb":
                raise ValueError(
                    f"{task} 需要 descriptors.csv(3 维理化列, pid 不用, 修订6 R6-3)")
            raise ValueError("T3 需要 descriptors.csv")
        dsub = descriptors.loc[meta.loc[rows, "idx"].to_numpy()]
        if task == "T3pb":
            return dsub[list(T3PB_COLS)].to_numpy(dtype=np.float32)
        order = ("volume_A3", "hydrophobic_sasa_A2", "net_charge",
                 "pid_FGFR1", "pid_FGFR2", "pid_FGFR3", "pid_FGFR4")
        return dsub[list(order)].to_numpy(dtype=np.float32)

    tr = s[s["side"] == "train"]
    te = s[s["side"] == "test"]
    rows_tr = tr["row_id"].to_numpy()
    rows_te = te["row_id"].to_numpy()
    Xtr_m = feature_matrix(tr)
    Xte_m = feature_matrix(te)
    # 向量类任务 -> 所加载 vectors 实际维度(G5=256 / G5b P2M=512, 泛化口径);
    # T3pb -> 3 维理化描述子; T3 -> 7 维原口径。
    want_dim = {"T1": expected_vec_dim, "T1p": expected_vec_dim, "T2": expected_vec_dim,
                "T2pb": expected_vec_dim, "T4": expected_vec_dim,
                "T3pb": len(T3PB_COLS), "T3": 7}[task]
    if Xtr_m.shape[1] != want_dim or Xte_m.shape[1] != want_dim:
        raise SplitIntegrityError(
            f"{task} 特征维度错接: train={Xtr_m.shape} test={Xte_m.shape}, "
            f"期望 {want_dim} 维")
    if (not np.isfinite(Xtr_m).all()) or (not np.isfinite(Xte_m).all()):
        raise SplitIntegrityError(f"{task} 特征矩阵含非有限值(NaN/Inf)")
    return TaskDataset(
        task=task, seed=seed, labels=tuple(labels),
        X_train=Xtr_m,
        y_train=_labels_to_int(y_of(tr).tolist(), tuple(labels)),
        X_test=Xte_m,
        y_test=_labels_to_int(y_of(te).tolist(), tuple(labels)),
        cluster_train=meta.loc[rows_tr, "cluster_id"].astype(str).to_numpy(),
        cluster_test=meta.loc[rows_te, "cluster_id"].astype(str).to_numpy(),
        uniprot_train=meta.loc[rows_tr, "uniprot"].astype(str).to_numpy(),
        uniprot_test=meta.loc[rows_te, "uniprot"].astype(str).to_numpy(),
        meta_train=meta.loc[rows_tr].copy(),
        meta_test=meta.loc[rows_te].copy(),
        excluded=excluded,
    )


def support_table(ds):
    """train/test 侧支持度: 口袋 / cluster / UniProt 三级(冻结文档 §D3)。"""
    out = {}
    for side, y, cl, up in (("train", ds.y_train, ds.cluster_train, ds.uniprot_train),
                            ("test", ds.y_test, ds.cluster_test, ds.uniprot_test)):
        per = {}
        for ci, lab in enumerate(ds.labels):
            m = y == ci
            per[lab] = {"pockets": int(m.sum()),
                        "clusters": int(len(set(cl[m].tolist()))),
                        "uniprots": int(len(set(up[m].tolist())))}
        out[side] = {"total": {"pockets": int(len(y)),
                               "clusters": int(len(set(cl.tolist()))),
                               "uniprots": int(len(set(up.tolist())))},
                     "per_class": per}
    return out
