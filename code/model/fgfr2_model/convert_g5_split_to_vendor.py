#!/usr/bin/env python3
# fgfr2_model/scripts/convert_g5_split_to_vendor.py
#
# STATUS (v4_b1, 2026-10-05)
# works: G5 cluster split CSV → vendor 训练管线同构 split.pt（train/val/test =
#   位置索引列表，Subset(dataset, indices) 语义）。索引链与 check_fgfr_train_support.py
#   同源：位置 i --(lmdb 键字节序表, 禁 range 假设, 17587 空洞)--> slot
#   --(anno_master.idx)--> uniprot/family。三条硬门断言（见下）全过才落盘，
#   任一不过 → 删临时文件 + 退出码非零，不产出。
# known issues: slot→protein_filename 优先读 <lmdb 目录>/lmdb_index_map.json
#   （export_lmdb_index_map.py 的 G5 冻结产物，键集一致性硬校验）；JSON 缺失时
#   兜底 stub-unpickle 逐条读 LMDB（慢但零额外依赖，语义与导出脚本逐行一致）。
# unverified assumptions: ① vendor split.pt 的值是位置索引（Subset 语义，
#   vendor datasets/__init__.py + pl_pair_dataset._connect_db keys 字节序——
#   Day A 已在远端读原件确认 train/val/test 三键、int 列表）；② G5 split 纳入
#   口径 165,630 = LMDB 166,500 - 870 未覆盖（835 空标签 + 35 non_kinase，
#   2026-10-05 远端预检）——两侧都不含这 870，与 vendor 原件只覆盖 100,090/166,500
#   的行为同构；③ FGFR 全部（654=357+290+0+7）在 G5 train 侧（cluster 级 80/20，
#   远端预检 train=132240/test=33390，FGFR test=0）。
#
# 用途：FGFR2 B1 开训门禁 FAIL 后的既定决策——换 G5 cluster split
#   （anno/split_20260921.csv 等）使 train 侧带 FGFR 监督。本脚本把 G5 的
#   protein_filename+side 表转成 vendor get_dataset 直接可吃的位置索引 pt。
#
# val 语义决策（2026-10-05 读 vendor 原件 crossdocked_pocket10_pose_split.pt）：
#   原件 val=[]（空列表）；train_contrastive_v4b1.build_triple_subsets 只消费
#   subsets["train"]/["test"]。→ 新 split val=[]（vendor 同构；且不从 train 切
#   5% 才能保住断言② 的 train FGFR=654 全量监督）。
#
# 三条硬门断言（不过即退出码 1、不产出）：
#   ASSERT-1 同一 UniProt 的所有键同侧（anno_master.csv join uniprot 后断言）
#   ASSERT-2 转换产物从磁盘回读（check_fgfr_train_support.py 同款逻辑：
#     位置→字节序 slot→anno family），train 侧 FGFR 必须精确 =
#     --expect-train-fgfr（默认 654）且逐家族 = --expect-fgfr-breakdown
#     （默认 357,290,0,7 = fgfr1..4），test 侧 FGFR 必须 = 0
#   ASSERT-3 train∩test=∅ 且 |train∪test| = --expect-total（默认 165630，
#     = G5 split CSV 行数）
#
# 用法（远端 targetdiff env，绝对路径）：
#   python3 convert_g5_split_to_vendor.py \
#       --lmdb data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb \
#       --g5-split-csv anno/split_20260921.csv \
#       --anno anno/anno_master.csv \
#       --out data/split_v4b1_g5_s20260921.pt \
#       --report logs/convert_g5_split_s20260921.json
#
# 退出码：0 = 三断言全过且已产出；1 = 任一断言失败（无产出）；2 = 前置数据错误。

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

# ---- 家族口径（与 check_fgfr_train_support.py / contrastive_model_v4b1.py 一致；
#      本脚本零 fgfr2_model 依赖，可独立 scp 到任意机器跑） ----
N_FAMILY = 8
FAMILY_NAMES = ("fgfr1", "fgfr2", "fgfr3", "fgfr4",
                "other_rtk", "non_rtk_kinase", "non_kinase", "unknown")
FGFR_IDX = (0, 1, 2, 3)
UNKNOWN_FAMILY_IDX = 7
_FAMILY_ALIASES = {"f1": "fgfr1", "f2": "fgfr2", "f3": "fgfr3", "f4": "fgfr4"}

_ANNO_FAMILY_COLS = ("family_label", "family", "family_name")
_ANNO_SLOT_COLS = ("idx", "slot", "pocket_idx")
_ANNO_UNIPROT_COLS = ("uniprot", "uniprot_id", "uniprot_acc")
_SIDE_COLS = ("split", "side")


def _family_label_to_idx(label):
    """家族字符串 → idx（与 check_fgfr_train_support._family_label_to_idx 同款）。"""
    key = str(label).strip().lower()
    if not key or key in ("ambiguous", "no_mapping", "nan", "none", "na", "unknown"):
        return UNKNOWN_FAMILY_IDX
    key = _FAMILY_ALIASES.get(key, key)
    return FAMILY_NAMES.index(key) if key in FAMILY_NAMES else UNKNOWN_FAMILY_IDX


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def byte_ordered_keys(lmdb_path):
    """枚举真实 lmdb 键 → 字节序 slot 列表（= vendor self.keys 的 int 化）。

    vendor PocketLigandPairDataset._connect_db:
        self.keys = list(txn.cursor().iternext(values=False))   # 键字节升序
    位置 i 的真实 slot = byte_ordered_keys(...)[i]。禁 range 假设（17587 空洞）。
    """
    import lmdb  # 延迟导入

    db = lmdb.open(str(lmdb_path), map_size=10 * (1024 ** 3), create=False,
                   subdir=False, readonly=True, lock=False, readahead=False,
                   meminit=False)
    with db.begin() as txn:
        keys = [int(k) for k in txn.cursor().iternext(values=False)]
    db.close()
    return sorted(keys, key=lambda i: str(i).encode("ascii"))


# ---- stub-unpickler（与 export_lmdb_index_map.py 逐行同款：不依赖 torch
#      即可读条目 dict 的 protein_filename 字段） ----

class _Stub(object):
    def __init__(self, *a, **k):
        pass


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _Stub

    def persistent_load(self, pid):
        return None


def _filename_of(buf):
    d = _StubUnpickler(io.BytesIO(buf)).load()
    fn = d.get("protein_filename") if hasattr(d, "get") else None
    return fn if isinstance(fn, str) and fn else None


def load_slot_filenames(lmdb_path, keys, index_map_path):
    """slot → protein_filename（全量）。优先 index-map JSON（键集硬校验），
    缺失则 stub-unpickle 逐条读 LMDB。"""
    if index_map_path and os.path.exists(index_map_path):
        with open(index_map_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        raw = m.get("index_map")
        if not isinstance(raw, dict):
            raise ValueError(f"index map 缺 index_map 字段: {index_map_path}")
        slot_fn = {}
        nulls = 0
        for k, v in raw.items():
            if not v:
                nulls += 1
                continue
            slot_fn[int(k)] = str(v)
        if set(slot_fn.keys()) != set(keys):
            raise ValueError(
                f"index map 键集与 lmdb 枚举键集不一致: json={len(slot_fn)} "
                f"lmdb={len(keys)} 交集={len(set(slot_fn) & set(keys))}")
        if nulls:
            raise ValueError(f"index map 有 {nulls} 个空 protein_filename 键")
        print(f"[conv] slot→filename 来源: {index_map_path} (entries={len(slot_fn)})")
        return slot_fn
    # 兜底：直接读 lmdb 条目（慢路径）
    import lmdb
    print(f"[conv] index map 不存在({index_map_path})——stub-unpickle 逐条读 lmdb")
    db = lmdb.open(str(lmdb_path), map_size=10 * (1024 ** 3), create=False,
                   subdir=False, readonly=True, lock=False, readahead=False,
                   meminit=False)
    slot_fn = {}
    with db.begin() as txn:
        for slot in keys:
            buf = txn.get(str(slot).encode())
            if buf is None:
                raise ValueError(f"lmdb 缺键 {slot}（与枚举键集矛盾）")
            fn = _filename_of(buf)
            if not fn:
                raise ValueError(f"lmdb 键 {slot} 条目无 protein_filename")
            slot_fn[slot] = fn
    db.close()
    return slot_fn


def load_anno(anno_csv):
    """anno_master.csv → {slot: {protein_filename, uniprot, family_idx}} +
    fn→slot 唯一表（fn 重复即数据异常，硬失败）。"""
    rows = {}
    fn_slot = {}
    n_rows = dup = 0
    with open(anno_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if "protein_filename" not in cols:
            raise ValueError(f"anno 缺 protein_filename 列（实际列: {cols}）")
        fam_col = next((c for c in _ANNO_FAMILY_COLS if c in cols), None)
        slot_col = next((c for c in _ANNO_SLOT_COLS if c in cols), None)
        uni_col = next((c for c in _ANNO_UNIPROT_COLS if c in cols), None)
        if fam_col is None or slot_col is None or uni_col is None:
            raise ValueError(f"anno 缺家族/slot/uniprot 列（实际列: {cols}）")
        for row in reader:
            n_rows += 1
            try:
                slot = int(str(row[slot_col]).strip())
            except ValueError:
                continue
            fn = (row.get("protein_filename") or "").strip()
            if not fn:
                continue
            if fn in fn_slot:
                dup += 1
                continue
            fn_slot[fn] = slot
            rows[slot] = {
                "protein_filename": fn,
                "uniprot": (row.get(uni_col) or "").strip(),
                "family_idx": _family_label_to_idx(row.get(fam_col)),
            }
    if dup:
        raise ValueError(f"anno protein_filename 重复 {dup} 行（G5 冻结应唯一）")
    return {"rows": rows, "fn_slot": fn_slot, "n_rows": n_rows,
            "fam_col": fam_col, "slot_col": slot_col, "uni_col": uni_col}


def load_g5_split(csv_path):
    """G5 split CSV → fn→side 表。side 仅允许 train/test（val 在 G5 侧不存在）。"""
    side_of = {}
    n_rows = dup = 0
    bad_sides = defaultdict(int)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if "protein_filename" not in cols:
            raise ValueError(f"g5 split 缺 protein_filename 列（实际列: {cols}）")
        side_col = next((c for c in _SIDE_COLS if c in cols), None)
        if side_col is None:
            raise ValueError(f"g5 split 缺 side 列（候选 {list(_SIDE_COLS)}，"
                             f"实际列: {cols}）")
        for row in reader:
            n_rows += 1
            fn = (row.get("protein_filename") or "").strip()
            side = (row.get(side_col) or "").strip().lower()
            if not fn:
                continue
            if fn in side_of:
                dup += 1
                continue
            if side not in ("train", "test"):
                bad_sides[side] += 1
                continue
            side_of[fn] = side
    if dup:
        raise ValueError(f"g5 split protein_filename 重复 {dup} 行")
    if bad_sides:
        raise ValueError(f"g5 split 出现非 train/test 的 side 值: "
                         f"{dict(bad_sides)}")
    return {"side_of": side_of, "n_rows": n_rows, "side_col": side_col}


def recount_from_disk(pt_path, keys, anno_rows):
    """check_fgfr_train_support.summarize_support 同款回读逻辑（刻意内嵌副本，
    零包依赖）：位置索引 → 字节序 slot → anno family 计数。"""
    split = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(split, dict) or set(split.keys()) != {"train", "val", "test"}:
        raise ValueError(f"split 键非 {{train,val,test}}: "
                         f"{sorted(split.keys()) if isinstance(split, dict) else type(split)}")
    out = {}
    for side in ("train", "val", "test"):
        v = split[side]
        if torch.is_tensor(v):
            v = v.tolist()
        values = [int(x) for x in v]
        counts = {i: 0 for i in range(N_FAMILY)}
        n_oor = n_noanno = 0
        for x in values:
            if not (0 <= x < len(keys)):          # positional 越界 = 索引链断裂
                n_oor += 1
                counts[UNKNOWN_FAMILY_IDX] += 1
                continue
            info = anno_rows.get(keys[x])
            if info is None:
                n_noanno += 1
                counts[UNKNOWN_FAMILY_IDX] += 1
            else:
                counts[info["family_idx"]] += 1
        out[side] = {
            "n": len(values), "per_family": dict(counts),
            "fgfr_total": sum(counts[i] for i in FGFR_IDX),
            "n_out_of_range": n_oor, "n_slot_not_in_anno": n_noanno,
        }
    return out


def _fail(msg, code=1):
    print(f"[conv] FAIL: {msg}")
    sys.exit(code)


def main():
    ap = argparse.ArgumentParser(
        description="G5 cluster split → vendor 同构位置索引 split.pt（三硬门断言）")
    ap.add_argument("--lmdb", required=True,
                    help="主训练 lmdb（单文件；键字节序 ground truth）")
    ap.add_argument("--g5-split-csv", required=True, help="G5 split CSV")
    ap.add_argument("--anno", required=True, help="anno_master.csv（UniProt/family join）")
    ap.add_argument("--out", required=True, help="输出 split.pt 路径")
    ap.add_argument("--index-map", default=None,
                    help="slot→protein_filename JSON（默认 <lmdb 目录>/lmdb_index_map.json，"
                         "存在即用并做键集硬校验；缺失则 stub-unpickle 读 lmdb）")
    ap.add_argument("--vendor-ref", default=None,
                    help="可选：vendor 原 split.pt（打印其 val 语义作对照记录）")
    ap.add_argument("--expect-train-fgfr", type=int, default=654)
    ap.add_argument("--expect-fgfr-breakdown", default="357,290,0,7",
                    help="fgfr1,fgfr2,fgfr3,fgfr4 期望计数（默认 357,290,0,7）")
    ap.add_argument("--expect-total", type=int, default=165630,
                    help="train∪test 期望条数（= G5 split CSV 行数）")
    ap.add_argument("--report", default=None, help="可选 JSON 报告输出路径")
    args = ap.parse_args()

    t0 = time.time()
    for p, name in ((args.lmdb, "lmdb"), (args.g5_split_csv, "g5-split-csv"),
                    (args.anno, "anno")):
        if not os.path.exists(p):
            print(f"[conv] ERROR: {name} 文件不存在: {p}")
            sys.exit(2)

    expect_breakdown = tuple(int(x) for x in
                             args.expect_fgfr_breakdown.replace(" ", "").split(","))

    # ---- val 语义决策记录（vendor 原件对照） ----
    print("[conv] val 决策: 输出 val=[]（vendor 原件语义空集；训练脚本只消费 "
          "train/test 子集；切 5% 会稀释 train FGFR 监督）")
    if args.vendor_ref and os.path.exists(args.vendor_ref):
        ref = torch.load(args.vendor_ref, map_location="cpu", weights_only=False)
        ref_val = ref.get("val", None) if isinstance(ref, dict) else None
        ref_val_n = len(ref_val) if hasattr(ref_val, "__len__") else -1
        print(f"[conv] vendor 原件 {args.vendor_ref}: keys={sorted(ref.keys())} "
              f"train={len(ref.get('train', []))} val={ref_val_n} "
              f"test={len(ref.get('test', []))} → val 语义={'空集' if ref_val_n == 0 else '非空!'}")
        if ref_val_n != 0:
            print("[conv] WARNING: vendor 原件 val 非空——本产物 val=[] 与其分歧，"
                  "请人工确认训练脚本 val 消费路径")

    # ---- 1) LMDB 键字节序（vendor self.keys 等价） ----
    keys = byte_ordered_keys(args.lmdb)
    print(f"[conv] lmdb: {args.lmdb} keys={len(keys)} (字节序, max={keys[-1]}, "
          f"size={os.path.getsize(args.lmdb)}B)")

    # ---- 2) slot → protein_filename ----
    index_map = args.index_map or os.path.join(
        os.path.dirname(os.path.abspath(args.lmdb)), "lmdb_index_map.json")
    slot_fn = load_slot_filenames(args.lmdb, keys, index_map)
    fn_slot = {}
    for slot, fn in slot_fn.items():
        if fn in fn_slot:
            _fail(f"LMDB protein_filename 跨 slot 重复: {fn}", code=2)
        fn_slot[fn] = slot

    # ---- 3) G5 split CSV ----
    g5 = load_g5_split(args.g5_split_csv)
    print(f"[conv] g5 split: {args.g5_split_csv} rows={g5['n_rows']} "
          f"(side_col={g5['side_col']}) train={sum(1 for s in g5['side_of'].values() if s == 'train')} "
          f"test={sum(1 for s in g5['side_of'].values() if s == 'test')} "
          f"sha256={sha256_file(args.g5_split_csv)}")
    missing = [fn for fn in g5["side_of"] if fn not in fn_slot]
    if missing:
        _fail(f"G5 split 有 {len(missing)} 个 protein_filename 不在 LMDB（如 "
              f"{missing[:3]}）——纳入口径与 LMDB 不一致", code=2)

    # ---- 4) anno join ----
    anno = load_anno(args.anno)
    anno_rows = anno["rows"]
    print(f"[conv] anno: {args.anno} rows={anno['n_rows']} slots={len(anno_rows)} "
          f"(fam_col={anno['fam_col']}, slot_col={anno['slot_col']}, uni_col={anno['uni_col']})")
    anno_only = set(anno["fn_slot"]) - set(fn_slot)
    lmdb_only = set(fn_slot) - set(anno["fn_slot"])
    if anno_only or lmdb_only:
        _fail(f"anno 与 LMDB 的 protein_filename 集不一致: anno-only={len(anno_only)} "
              f"lmdb-only={len(lmdb_only)}——join 键断裂，断言不可信", code=2)

    # ---- 5) 位置分配（pos 升序天然有序；未覆盖 870 落两侧之外） ----
    train_pos, test_pos, uncovered = [], [], []
    uncovered_fams = defaultdict(int)
    for pos, slot in enumerate(keys):
        side = g5["side_of"].get(slot_fn[slot])
        if side == "train":
            train_pos.append(pos)
        elif side == "test":
            test_pos.append(pos)
        else:
            uncovered.append(pos)
            uncovered_fams[FAMILY_NAMES[anno_rows[slot]["family_idx"]]] += 1
    print(f"[conv] 分配: train={len(train_pos)} val=0 test={len(test_pos)} "
          f"uncovered={len(uncovered)} {dict(uncovered_fams)}")

    # ---- 6) 写临时文件并从磁盘回读（断言② 的"转换后回读"要求） ----
    payload = {"train": train_pos, "val": [], "test": test_pos}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, str(tmp))
    recount = recount_from_disk(str(tmp), keys, anno_rows)

    ok = True

    # ================= ASSERT 1/3 =================
    print("[conv] ================ ASSERT 1/3: 同一 UniProt 的所有键同侧 ================")
    uni_sides = defaultdict(set)
    uni_missing = 0
    for fn, side in g5["side_of"].items():
        slot = fn_slot[fn]
        uni = anno_rows.get(slot, {}).get("uniprot", "")
        if not uni:
            uni_missing += 1
            continue
        uni_sides[uni].add(side)
    viol = {u: sorted(v) for u, v in uni_sides.items() if len(v) > 1}
    n_uni = len(uni_sides)
    print(f"[conv] join 后 uniprot 数={n_uni}（无 uniprot 行={uni_missing}）；"
          f"跨侧 uniprot={len(viol)}")
    if viol:
        for u, v in list(viol.items())[:10]:
            print(f"[conv]   跨侧: {u} -> {v}")
    a1 = (len(viol) == 0)
    print(f"[conv] ASSERT-1 {'PASS' if a1 else 'FAIL'}")
    ok = ok and a1

    # ================= ASSERT 2/3 =================
    print("[conv] ================ ASSERT 2/3: 回读 train FGFR = 期望（同款门禁逻辑） ================")
    for side in ("train", "val", "test"):
        info = recount[side]
        fam_str = " | ".join(f"{FAMILY_NAMES[i]}={info['per_family'][i]}"
                             for i in range(N_FAMILY))
        print(f"[conv] {side:5s}: n={info['n']} FGFR_total={info['fgfr_total']} "
              f"| {fam_str} | out_of_range={info['n_out_of_range']} "
              f"not_in_anno={info['n_slot_not_in_anno']}")
    tr = recount["train"]
    got_bd = tuple(tr["per_family"][i] for i in FGFR_IDX)
    cond = (tr["fgfr_total"] == args.expect_train_fgfr
            and got_bd == expect_breakdown
            and recount["test"]["fgfr_total"] == 0
            and tr["n_out_of_range"] == 0 and tr["n_slot_not_in_anno"] == 0)
    print(f"[conv] train FGFR 总数 {tr['fgfr_total']} (期望 {args.expect_train_fgfr})；"
          f"逐家族 fgfr1..4 = {got_bd} (期望 {expect_breakdown})；"
          f"test FGFR = {recount['test']['fgfr_total']} (期望 0)")
    a2 = cond
    print(f"[conv] ASSERT-2 {'PASS' if a2 else 'FAIL'}")
    ok = ok and a2

    # ================= ASSERT 3/3 =================
    print("[conv] ================ ASSERT 3/3: train∩test=∅ 且并集=纳入口径 ================")
    inter = set(train_pos) & set(test_pos)
    union = set(train_pos) | set(test_pos)
    a3 = (len(inter) == 0
          and len(union) == args.expect_total
          and len(union) == g5["n_rows"]
          and len(union) + len(uncovered) == len(keys))
    print(f"[conv] |train∩test|={len(inter)} (期望 0)；|train∪test|={len(union)} "
          f"(期望 {args.expect_total}；G5 CSV 行数 {g5['n_rows']})；"
          f"uncovered={len(uncovered)}；union+uncovered={len(union) + len(uncovered)} "
          f"(键总数 {len(keys)})")
    print(f"[conv] ASSERT-3 {'PASS' if a3 else 'FAIL'}")
    ok = ok and a3

    if not ok:
        os.remove(str(tmp))
        _fail("断言未全过——已删除临时产物，不产出 split 文件")

    # ---- 落盘 + 台账 ----
    os.replace(str(tmp), str(out))
    out_sha = sha256_file(str(out))
    print(f"[conv] ALL 3 ASSERTIONS PASS → {out} "
          f"({os.path.getsize(str(out))}B, sha256={out_sha})")
    print(f"[conv] elapsed {time.time() - t0:.1f}s")

    if args.report:
        rep = {
            "lmdb": str(args.lmdb), "lmdb_size_bytes": os.path.getsize(args.lmdb),
            "lmdb_keys": len(keys),
            "g5_split_csv": str(args.g5_split_csv),
            "g5_split_sha256": sha256_file(args.g5_split_csv),
            "anno": str(args.anno), "anno_rows": anno["n_rows"],
            "out": str(out), "out_sha256": out_sha,
            "out_size_bytes": os.path.getsize(str(out)),
            "val_semantics": "[]（vendor 原件空集语义；train/test 之外的 870 未覆盖键不在任何侧）",
            "n_train": len(train_pos), "n_val": 0, "n_test": len(test_pos),
            "n_uncovered": len(uncovered),
            "uncovered_family_counts": dict(uncovered_fams),
            "n_uniprot": n_uni, "n_uniprot_cross_side": len(viol),
            "recount": {
                side: {"n": recount[side]["n"],
                       "fgfr_total": recount[side]["fgfr_total"],
                       "per_family": {FAMILY_NAMES[i]: recount[side]["per_family"][i]
                                      for i in range(N_FAMILY)}}
                for side in ("train", "val", "test")},
            "expect": {"train_fgfr": args.expect_train_fgfr,
                       "fgfr_breakdown_fgfr1_to_4": list(expect_breakdown),
                       "total": args.expect_total},
            "assertions": {"assert1_uniprot_same_side": a1,
                           "assert2_train_fgfr": a2,
                           "assert3_disjoint_union": a3},
            "elapsed_sec": round(time.time() - t0, 1),
        }
        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
        print(f"[conv] report → {rep_path}")

    sys.exit(0)


if __name__ == "__main__":
    main()
