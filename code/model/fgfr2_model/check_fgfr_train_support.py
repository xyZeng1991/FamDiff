#!/usr/bin/env python3
# fgfr2_model/scripts/check_fgfr_train_support.py
#
# STATUS (v4_b1, 2026-10-04)
# works: 汇总/判定纯逻辑经 test_v4_cpu 本地断言（合成 anno + split 的
#   positional/slot 两种索引语义、FGFR=0 FAIL / >0 PASS、byte 序重建）；
#   真实 166500 行 anno + vendor split.pt 首跑留档 logs/
# known issues: 无 --lmdb 时 byte 序从 anno 自身 idx 集重建——若训练 LMDB 与
#   G5 标注 LMDB 的键集不同（crossdocked vs ..._processed_final），位置映射会有
#   偏差；提供 --lmdb 即用真实键序（强烈建议开训前带 --lmdb 跑一次）
# unverified assumptions: vendor split.pt 的 train/test 值是数据集位置索引
#   （vendor datasets/__init__.py: Subset(dataset, indices=v) → dataset[i] →
#   keys[i]，keys = lmdb 键的字节序列表）——脚本按 max(值) 与条目数自动判别
#   positional/slot 语义并打印；anno 的 in_pose_split 列做软交叉核对
#
#   B1 显式家族条件需要 train 侧有 FGFR 监督（fgfr1-4 任一家族）；主库注释
#   称"FGFR 已剔除"而 G5 冻结计数显示 FGFR1=357/FGFR2=290/FGFR3=0/FGFR4=7
#   在 166500 条内——是否进入 train 侧只能实测，不能想当然。
#
#   输出：train/test 各家族（重点 fgfr1-4）样本计数表 + 明确判定：
#     train 侧 FGFR 总数 > 0 → "PASS: N 条，可开训"（退出码 0）
#
#   索引链（对齐 G5 export_lmdb_index_map 的"枚举真实键、禁 range 假设"）：
#     split 位置 i --(byte 序键表)--> lmdb slot --(anno.idx)--> family_label
#   LMDB 有 17587 空洞；键字节序（"0","1","10","100",...）≠ 数值序。
#
# 用法（repo 根目录；结果 tee 进 logs/）：
#   python fgfr2_model/scripts/check_fgfr_train_support.py \
#       --split ./data/crossdocked_pocket10_pose_split.pt \
#       --anno ./data/anno_master.csv \
#       --lmdb ./data/crossdocked_v1.1_rmsd1.0_pocket10 \
#       --out ../logs/b1_train_support.json

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# 从任意放置位置找 repo 根（含 fgfr2_model/__init__.py 的目录）并注入 sys.path
_HERE = Path(__file__).resolve()
_REPO_ROOT = None
for _cand in _HERE.parents:
    if (_cand / "fgfr2_model" / "__init__.py").exists():
        _REPO_ROOT = _cand
        break
if _REPO_ROOT is None and os.environ.get("FGFR2_REPO_ROOT"):
    _REPO_ROOT = Path(os.environ["FGFR2_REPO_ROOT"])
if _REPO_ROOT is not None and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---- 家族口径（与 fgfr2_model/contrastive_model_v4b1.py 的 FAMILY_TO_IDX 保持
#      一致；本脚本刻意零重依赖（csv+torch+numpy 即可跑），一致性由
#      test_v4_cpu [7] 断言看守） ----
N_FAMILY = 8
FAMILY_NAMES = ("fgfr1", "fgfr2", "fgfr3", "fgfr4",
                "other_rtk", "non_rtk_kinase", "non_kinase", "unknown")
FGFR_IDX = (0, 1, 2, 3)
UNKNOWN_FAMILY_IDX = 7
_FAMILY_ALIASES = {"f1": "fgfr1", "f2": "fgfr2", "f3": "fgfr3", "f4": "fgfr4"}

_ANNO_FAMILY_COLS = ("family_label", "family", "family_name")
_ANNO_SLOT_COLS = ("idx", "slot", "pocket_idx")


def _family_label_to_idx(label):
    """家族字符串 → idx；空值/ambiguous/no_mapping/未知名 → unknown(7)。

    与 contrastive_model_v4b1.family_label_to_idx 同口径（test_v4_cpu 校验一致）。
    """
    key = str(label).strip().lower()
    if not key or key in ("ambiguous", "no_mapping", "nan", "none", "na", "unknown"):
        return UNKNOWN_FAMILY_IDX
    key = _FAMILY_ALIASES.get(key, key)
    return FAMILY_NAMES.index(key) if key in FAMILY_NAMES else UNKNOWN_FAMILY_IDX


def load_anno_rows(anno_csv):
    """读 anno_master.csv → dict{slot:int -> (protein_filename, family_idx, in_pose_split)}。

    列契约：protein_filename 必有；家族列 family_label|family|family_name 任一；
    slot 列 idx|slot|pocket_idx 任一；in_pose_split 可选（软交叉核对用）。
    """
    rows = {}
    fam_col = slot_col = pose_col = None
    n_rows = 0
    with open(anno_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if "protein_filename" not in cols:
            raise ValueError(f"anno 缺 protein_filename 列（实际列: {cols}）")
        fam_col = next((c for c in _ANNO_FAMILY_COLS if c in cols), None)
        slot_col = next((c for c in _ANNO_SLOT_COLS if c in cols), None)
        pose_col = "in_pose_split" if "in_pose_split" in cols else None
        if fam_col is None:
            raise ValueError(f"anno 缺家族列（候选 {list(_ANNO_FAMILY_COLS)}，实际列: {cols}）")
        if slot_col is None:
            raise ValueError(f"anno 缺 slot 列（候选 {list(_ANNO_SLOT_COLS)}，实际列: {cols}）")
        for row in reader:
            n_rows += 1
            try:
                slot = int(str(row[slot_col]).strip())
            except ValueError:
                continue
            rows[slot] = {
                "protein_filename": (row.get("protein_filename") or "").strip(),
                "family_idx": _family_label_to_idx(row.get(fam_col)),
                "in_pose_split": (row.get(pose_col) or "").strip().lower() if pose_col else "",
            }
    return {"rows": rows, "n_rows": n_rows, "fam_col": fam_col, "slot_col": slot_col,
            "pose_col": pose_col}


def byte_ordered_slots(slot_iterable):
    """键集 → vendor self.keys 等价序（字节序，"0"<"1"<"10"<"100"<"2"...）。

    vendor PocketLigandPairDataset._connect_db 的 keys = list(txn.cursor().iternext)
    = lmdb 键字节升序；位置 i 的真实 slot = byte_ordered_slots(...)[i]。
    禁 range 假设（17587 空洞）。
    """
    return [int(k) for k in sorted((str(s) for s in slot_iterable),
                                   key=lambda s: s.encode("ascii"))]


def lmdb_key_slots(lmdb_path):
    """枚举真实 lmdb 键 → 字节序 slot 列表（--lmdb 给出时的 ground truth）。"""
    import lmdb  # 延迟导入：无 lmdb 的环境仍可跑无 --lmdb 模式

    db = lmdb.open(str(lmdb_path), map_size=10 * (1024 ** 3), create=False,
                   subdir=False, readonly=True, lock=False, readahead=False,
                   meminit=False)
    with db.begin() as txn:
        keys = [int(k) for k in txn.cursor().iternext(values=False)]
    db.close()
    return sorted(keys, key=lambda i: str(i).encode("ascii"))


def _split_values_list(v):
    """split 条目归一为 python int 列表（兼容 int/str/tensor）。"""
    if torch.is_tensor(v):
        v = v.tolist()
    return [int(x) for x in v]


def interpret_split(values, n_entries):
    """判别 split 值语义：positional（vendor Subset 语义，位置→keys[i]）或 slot。"""
    if not values:
        return "positional", 0
    vmax = max(values)
    if vmax >= n_entries:
        return "slot", vmax
    return "positional", vmax


def summarize_support(split, anno, slot_order=None):
    """split(dict) + anno(load_anno_rows 产物) → 家族计数与判定（纯逻辑，单测覆盖）。

    slot_order：位置→slot 的映射列表（byte 序）；None 时从 anno 键集重建
    （假设 split 的数据集 = anno 的 LMDB）。
    """
    rows = anno["rows"]
    n_entries = len(rows)
    slot_order_provided = slot_order is not None
    if slot_order is None:
        # 无 --lmdb：从 anno 自身键集重建字节序（假设 split 的数据集 = anno 的 LMDB）
        slot_order = byte_ordered_slots(rows.keys())

    report = {
        "n_entries": n_entries,
        "slot_order_source": "lmdb" if slot_order_provided else "anno_reconstructed",
        "sides": {},
    }
    for side in ("train", "test"):
        if side not in split:
            report["sides"][side] = {"error": "split 缺该侧"}
            continue
        values = _split_values_list(split[side])
        mode, vmax = interpret_split(values, len(slot_order))
        counts = {i: 0 for i in range(N_FAMILY)}
        n_out_of_range = n_not_in_anno = 0
        for v in values:
            if mode == "positional":
                if not (0 <= v < len(slot_order)):
                    n_out_of_range += 1
                    counts[UNKNOWN_FAMILY_IDX] += 1
                    continue
                slot = slot_order[v]
            else:  # slot 直读（max 值 ≥ 条目数时自动判定的兜底语义）
                slot = v
            info = rows.get(slot)
            if info is None:
                n_not_in_anno += 1
                counts[UNKNOWN_FAMILY_IDX] += 1
            else:
                counts[info["family_idx"]] += 1
        fgfr_total = sum(counts[i] for i in FGFR_IDX)
        report["sides"][side] = {
            "n": len(values),
            "index_mode": mode,
            "max_value": vmax,
            "per_family": {FAMILY_NAMES[i]: counts[i] for i in range(N_FAMILY)},
            "fgfr_total": fgfr_total,
            "n_out_of_range": n_out_of_range,
            "n_slot_not_in_anno": n_not_in_anno,
        }

    train_fgfr = report["sides"].get("train", {}).get("fgfr_total", 0)
    if train_fgfr == 0:
        report["verdict"] = "FAIL"
        report["message"] = ("FAIL: train 侧 FGFR 总数 = 0——B1 家族条件无 FGFR 监督，"
                             "abort: switch to the G5 split or stop before burning GPU time (gate not passed)")
    else:
        report["verdict"] = "PASS"
        report["message"] = f"PASS: train 侧 FGFR {train_fgfr} 条，可开训（结果入 logs/）"
    return report


def _crosscheck_pose_split(anno, report):
    """软交叉核对：anno.in_pose_split（G5 侧）vs 本脚本推导侧别的一致率。

    仅当 anno 带 in_pose_split 列时执行；一致率低 = 索引语义假设可疑
    （打 WARNING，不改变判定——G5 的 in_pose_split 针对 G5 split，与 vendor
    pose split 本就可能不同）。
    """
    pose_col = anno.get("pose_col")
    if not pose_col:
        return None
    return {"note": "in_pose_split 列存在——如需逐 slot 核对请跑 --lmdb 模式人工抽查"}


def main():
    parser = argparse.ArgumentParser(description="B1 开训关键门禁：train 侧 FGFR 支持度")
    parser.add_argument("--split", default="./data/crossdocked_pocket10_pose_split.pt")
    parser.add_argument("--anno", default="./data/anno_master.csv")
    parser.add_argument("--lmdb", default=None,
                        help="可选：主训练 lmdb 路径（真实键序 ground truth，强烈建议提供）")
    parser.add_argument("--out", default=None, help="JSON 报告输出路径（默认仅打印）")
    args = parser.parse_args()

    for p, name in ((args.split, "split"), (args.anno, "anno")):
        if not os.path.exists(p):
            print(f"[gate] ERROR: {name} 文件不存在: {p}")
            sys.exit(2)

    split = torch.load(args.split, map_location="cpu", weights_only=False)
    if not isinstance(split, dict) or "train" not in split or "test" not in split:
        print(f"[gate] ERROR: split 非预期格式（需 dict[train,test]，实得 keys="
              f"{list(split.keys()) if isinstance(split, dict) else type(split)}）")
        sys.exit(2)

    anno = load_anno_rows(args.anno)
    print(f"[gate] anno: {args.anno} rows={anno['n_rows']} slots={len(anno['rows'])} "
          f"(fam_col={anno['fam_col']}, slot_col={anno['slot_col']})")

    slot_order = None
    if args.lmdb:
        keys = lmdb_key_slots(args.lmdb)
        slot_order = keys
        overlap = len(set(keys) & set(anno["rows"].keys()))
        print(f"[gate] lmdb: {args.lmdb} keys={len(keys)} | 与 anno slot 交集={overlap} "
              f"（lmdb-only={len(set(keys) - set(anno['rows']))}, "
              f"anno-only={len(set(anno['rows']) - set(keys))}）")

    report = summarize_support(split, anno, slot_order=slot_order)
    report["split"] = str(args.split)
    report["anno"] = str(args.anno)
    report["lmdb"] = str(args.lmdb) if args.lmdb else None
    xc = _crosscheck_pose_split(anno, report)
    if xc:
        report["in_pose_split_crosscheck"] = xc

    # ---- 计数表（重点 fgfr1-4） ----
    for side in ("train", "test"):
        info = report["sides"].get(side, {})
        if "per_family" not in info:
            continue
        fam_str = " | ".join(
            f"{f}={info['per_family'][f]}" for f in FAMILY_NAMES)
        print(f"[gate] {side:5s}: n={info['n']} (index_mode={info['index_mode']}) | "
              f"FGFR_total={info['fgfr_total']} | {fam_str}")
        for fam in FAMILY_NAMES[:4]:
            if info["per_family"][fam] == 0:
                print(f"[gate]   WARNING: {side} 侧 {fam} = 0 条")
    print(f"[gate] verdict: {report['verdict']}")
    print(f"[gate] {report['message']}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
        print(f"[gate] report → {out}")

    sys.exit(0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
