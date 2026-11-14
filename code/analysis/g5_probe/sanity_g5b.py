# -*- coding: utf-8 -*-
"""G5b P2M 三 ckpt 正式运行前 sanity(只装数据, 不拟合)。

核对项(任一失败 exit=1):
  A. 三份 vectors_p2m_s20XX.npy 均 (166500, 512) float32 全有限;
  B. 旁列装载(同 G5: sidecar 标注空 -> anno_master 注入)与行对齐;
  C. descriptors 3 维理化列有限(T3pb);
  D. T1p/T2pb/T3pb 支持数 == 冻结参照(D0_D1_freeze.md / tk_binary_stats.json;
     s2021 全量三任务, s2022/s2023 各 T2pb 抽验)。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from loaders import build_task_dataset, load_descriptors, load_split, load_t2_labels, load_vectors

BASE = "data/g5"
ANNO = os.path.join(BASE, "anno")
SIDECAR = "vectors/sidecar.csv"
DESC = "vectors/descriptors.csv"
CKPTS = {"s2021": "vectors_p2m/vectors_p2m_s2021.npy",
         "s2022": "vectors_p2m/vectors_p2m_s2022.npy",
         "s2023": "vectors_p2m/vectors_p2m_s2023.npy"}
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
    report = {"checks": [], "fail": 0}

    def chk(name, ok, detail):
        report["checks"].append({"name": name, "pass": bool(ok), "detail": str(detail)})
        if not ok:
            report["fail"] += 1
        print(("[PASS] " if ok else "[FAIL] ") + name + " :: " + str(detail))

    Xs = {}
    for tag, path in CKPTS.items():
        X = np.load(path, mmap_mode="r")
        ok = (X.ndim == 2 and X.shape == (166500, 512) and X.dtype == np.float32
              and bool(np.isfinite(np.asarray(X, dtype=np.float32)).all()))
        Xs[tag] = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        chk(f"P2M 向量 {tag} 形状/有限", ok, f"{X.shape} {X.dtype}")

    X, meta, notes = load_vectors(CKPTS["s2021"], SIDECAR,
                                  annotate_from=os.path.join(ANNO, "anno_master.csv"))
    chk("旁列装载+标注注入(经 anno_master)", True,
        f"注入={notes['annotation_injected']}; 残留空={notes['remaining_empty_labels']}")
    chk("P2M 向量维度 == 旁列行数对齐", X.shape == (166500, 512) and len(meta) == 166500,
        f"X={X.shape}, meta={len(meta)}")
    desc = load_descriptors(DESC,
                            required_cols=("idx",) + tuple(DESC_MAP.keys()),
                            column_map=DESC_MAP)
    chk("descriptors 3 维理化列有限(T3pb)",
        bool(np.isfinite(desc[list(DESC_MAP)].to_numpy(dtype=np.float64)).all()),
        f"rows={len(desc)}")
    t2 = load_t2_labels(os.path.join(ANNO, "t2_labels.csv"))

    supports = {}
    mism = []
    plan = [("s2021", "T1p"), ("s2021", "T2pb"), ("s2021", "T3pb"),
            ("s2022", "T2pb"), ("s2023", "T2pb")]
    for tag, task in plan:
        for seed in SEEDS:
            split = load_split(os.path.join(ANNO, f"split_{seed}.csv"))
            ds = build_task_dataset(task, Xs[tag], meta, split, desc, seed,
                                    t2_labels=t2, expected_vec_dim=512)
            key = f"{task}_{tag}_{seed}"
            st = {"train": {}, "test": {}}
            for side, y in (("train", ds.y_train), ("test", ds.y_test)):
                for ci, lab in enumerate(ds.labels):
                    st[side][lab] = int((y == ci).sum())
            supports[key] = st
            expected = EXPECT_T1P if task == "T1p" else EXPECT_T2PB
            for side in ("train", "test"):
                for lab, want in expected[seed][side].items():
                    got = st[side].get(lab, 0)
                    if got != want:
                        mism.append(f"{task}/{tag} seed={seed} {side} {lab}: "
                                    f"got {got} expect {want}")
    chk("支持数对照冻结参照(全部组合)", not mism,
        "全部一致" if not mism else "; ".join(mism[:8]))
    report["supports"] = supports

    out = "data/g5b/sanity_g5b.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("sanity 报告: " + out)
    print("SANITY " + ("PASS" if report["fail"] == 0 else f"FAIL ({report['fail']})"))
    return 0 if report["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
