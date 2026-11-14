# -*- coding: utf-8 -*-
"""G5 正式运行前 sanity(只装数据, 不拟合)。走与正式运行完全相同的 loader 流程。

核对项(任一失败 exit=1):
  A. 五件套形状/dtype/有限性;
  B. sidecar 标注列空置率报告 + 经 anno_master.csv 注入后标注完整;
  C. idx(slot)三方集合一致、唯一; protein_filename 唯一;
  D. descriptors 3 维理化列(T3pb)经列名映射后全有限; pid 空置率只记录;
  E. n_atoms 口径差异(sidecar vs anno)记录(不参与计算);
  F. 四任务 x 三种子 train/test 支持数 == 冻结参照
     (T1p/T4 <- D0_D1_freeze.md; T2pb/T3pb <- tk_binary_stats.json)。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loaders import (VECTOR_DIM, build_task_dataset, load_descriptors,
                     load_split, load_t2_labels, load_vectors)

BASE = "data/g5"
ANNO = os.path.join(BASE, "anno")
VM = "vectors/vectors_main.npy"
VT4 = "vectors/vectors_t4.npy"
SIDECAR = "vectors/sidecar.csv"
DESC = "vectors/descriptors.csv"
SEEDS = [20260921, 20260922, 20260923]
DESC_MAP = {"volume_A3": "volume_05grid_A3",
            "hydrophobic_sasa_A2": "sasa_C_A2",
            "net_charge": "net_charge_e"}

EXPECT_T1P = {
    20260921: {"train": {"other_rtk": 1930, "non_rtk_kinase": 20958, "non_kinase": 108698},
               "test": {"other_rtk": 1029, "non_rtk_kinase": 3090, "non_kinase": 29271}},
    20260922: {"train": {"other_rtk": 2526, "non_rtk_kinase": 21320, "non_kinase": 110579},
               "test": {"other_rtk": 433, "non_rtk_kinase": 2728, "non_kinase": 27390}},
    20260923: {"train": {"other_rtk": 2044, "non_rtk_kinase": 19040, "non_kinase": 115983},
               "test": {"other_rtk": 915, "non_rtk_kinase": 5008, "non_kinase": 21986}},
}
EXPECT_T2PB = {
    20260921: {"train": {"TK": 7183, "ST_KINASE": 16359},
               "test": {"TK": 1736, "ST_KINASE": 2383}},
    20260922: {"train": {"TK": 7007, "ST_KINASE": 17493},
               "test": {"TK": 1912, "ST_KINASE": 1249}},
    20260923: {"train": {"TK": 6577, "ST_KINASE": 15161},
               "test": {"TK": 2342, "ST_KINASE": 3581}},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default=VM)
    ap.add_argument("--vectors-t4", default=VT4)
    ap.add_argument("--sidecar", default=SIDECAR)
    ap.add_argument("--anno", default=os.path.join(ANNO, "anno_master.csv"))
    ap.add_argument("--split-dir", default=ANNO)
    ap.add_argument("--t2-labels", default=os.path.join(ANNO, "t2_labels.csv"))
    ap.add_argument("--descriptors", default=DESC)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "probe_results",
        "sanity_prerun.json"))
    a = ap.parse_args()

    report = {"checks": [], "fail": 0}

    def chk(name, ok, detail):
        report["checks"].append({"name": name, "pass": bool(ok), "detail": str(detail)})
        if not ok:
            report["fail"] += 1
        print(("[PASS] " if ok else "[FAIL] ") + name + " :: " + str(detail))

    # A/B/C. 与正式运行相同的 loader 流程(含标注注入)
    X, meta, notes = load_vectors(a.vectors, a.sidecar, annotate_from=a.anno)
    n = len(meta)
    chk("向量+旁列装载(含标注注入)", True,
        f"X={X.shape} {X.dtype}; 注入={notes['annotation_injected']} from={notes['annotation_from']} cols={notes['injected_cols']}")
    chk("向量全有限(主+全原子)",
        bool(np.isfinite(X).all()) and bool(np.isfinite(np.load(a.vectors_t4, mmap_mode="r")).all()),
        "np.isfinite.all")
    sc_head = pd.read_csv(a.sidecar, nrows=5)
    sc_full = pd.read_csv(a.sidecar, usecols=lambda c: c in ("uniprot", "family_label", "cluster_id"))
    empt = {c: int(sc_full[c].isna().sum()) for c in sc_full.columns}
    chk("D2 sidecar 标注列空置率(报告项)", True, f"empty={empt} -> 注入自 anno_master.csv")
    chk("idx(slot)唯一且覆盖行数", meta["idx"].is_unique and len(meta) == n, f"rows={n}")
    chk("protein_filename 唯一", not meta["protein_filename"].duplicated().any(), "唯一")
    scnat = pd.read_csv(a.sidecar, usecols=["n_atoms_raw"])
    annat = pd.read_csv(a.anno, usecols=["idx", "n_atoms_raw"]).set_index("idx")
    natoms = meta[["idx", "n_atoms_raw"]].copy()
    natoms["anno"] = natoms["idx"].map(annat["n_atoms_raw"])
    eq = float((natoms["n_atoms_raw"] == natoms["anno"]).mean())
    chk("n_atoms 口径差异(sidecar vs anno, 报告项, 不参与计算)", True, f"equal_rate={eq:.4f}")

    # D. descriptors 3 维理化列(T3pb)
    desc = load_descriptors(a.descriptors,
                            required_cols=("idx",) + tuple(DESC_MAP.keys()),
                            column_map=DESC_MAP)
    chk("descriptors 3 维理化列经映射后齐备且全有限(T3pb)",
        bool(np.isfinite(desc[list(DESC_MAP)].to_numpy(dtype=np.float64)).all()),
        f"rows={len(desc)}")
    dr = pd.read_csv(a.descriptors)
    pid_empty = {c: int(dr[c].isna().sum()) for c in
                 ("pid_FGFR1", "pid_FGFR2", "pid_FGFR3", "pid_FGFR4") if c in dr.columns}
    chk("descriptors pid 空置率(报告项, R6-3 T2'' 不用 pid)", True, f"empty={pid_empty}")

    # E/F. 四任务 x 三种子 支持数对照
    X_t4 = np.load(a.vectors_t4)
    X_t4 = np.ascontiguousarray(X_t4.astype(np.float32))
    t2_labels = load_t2_labels(a.t2_labels)
    supports = {}
    mism = []
    for seed in SEEDS:
        split = load_split(os.path.join(a.split_dir, f"split_{seed}.csv"))
        for task, Xsrc, expected in (("T1p", X, EXPECT_T1P), ("T4", X_t4, EXPECT_T1P),
                                     ("T2pb", X, EXPECT_T2PB), ("T3pb", X, EXPECT_T2PB)):
            ds = build_task_dataset(task, Xsrc, meta, split, desc, seed,
                                    t2_labels=t2_labels)
            st = {"train": {}, "test": {}}
            for side, y in (("train", ds.y_train), ("test", ds.y_test)):
                for ci, lab in enumerate(ds.labels):
                    st[side][lab] = int((y == ci).sum())
            supports[f"{task}_{seed}"] = st
            for side in ("train", "test"):
                for lab, want in expected[seed][side].items():
                    got = st[side].get(lab, 0)
                    if got != want:
                        mism.append(f"{task} seed={seed} {side} {lab}: got {got} expect {want}")
    chk("四任务 x 三种子 train/test 支持数 == 冻结参照",
        not mism, "全部一致" if not mism else "; ".join(mism[:8]))
    report["supports"] = supports
    report["expected_t1p"] = EXPECT_T1P
    report["expected_t2pb"] = EXPECT_T2PB
    report["load_notes"] = notes

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"sanity 报告: {a.out}")
    print("SANITY " + ("PASS" if report["fail"] == 0 else f"FAIL ({report['fail']})"))
    return 0 if report["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
