#!/usr/bin/env python3
"""Kinome 级同源口袋审查——通道一（TargetDiff-format single-file lmdb）版。

07_kinome_check.py 的 lmdb 变体：lmdb 通道无 index.pkl，改用
pdb_uniprot_cache.json（05_leakage_check_lmdb.py 已填充，{pdb_id: [uniprot]}）
做 RTK / FGFR 家族归属判断，不重复查询 RCSB。

用法:
  python deploy/07_kinome_check_lmdb.py --lmdb <processed_final.lmdb> \\
      --cache pdb_uniprot_cache.json --out kinome_rtk_pockets.csv
"""
import argparse
import csv
import pickle
import re
from collections import defaultdict
from pathlib import Path

import lmdb

# 代表性 RTK 及代表口袋（按 R4 攻击面：VEGFR/PDGFR/KIT/FLT3/CSF1R/EGFR/ERBB2/INSR/IGF1R）
RTK_UNIPROT = {
    "P35968": "VEGFR2(KDR)",
    "P17948": "VEGFR1(FLT1)",
    "P35916": "VEGFR3(FLT4)",
    "P16234": "PDGFRA",
    "P09619": "PDGFRB",
    "P10721": "KIT",
    "P36888": "FLT3",
    "P07333": "CSF1R",
    "P00533": "EGFR",
    "P04626": "ERBB2",
    "P06213": "INSR",
    "P08069": "IGF1R",
}
FGFR_UNIPROT = {"P11362": "FGFR1", "P21802": "FGFR2", "P22607": "FGFR3", "P22455": "FGFR4"}
KINOME_REPORT = "kinome_rtk_pockets.csv"

NAME_RE = re.compile(r"/([0-9][a-z0-9]{3})_[^/]*\.pdb$")


def extract_pdbs(lmdb_path: str) -> list[str]:
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    pdbs = set()
    n = 0
    with env.begin() as txn:
        for _, v in txn.cursor():
            try:
                d = pickle.loads(v)
            except Exception:  # noqa: BLE001
                continue
            fn = d.get("protein_filename") or ""
            m = NAME_RE.search(fn)
            if m:
                pdbs.add(m.group(1))
            n += 1
    env.close()
    print(f"lmdb 条目: {n}；唯一源 PDB: {len(pdbs)}")
    return sorted(pdbs)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lmdb", required=True)
    parser.add_argument("--cache", default="pdb_uniprot_cache.json")
    parser.add_argument("--out", default=KINOME_REPORT)
    args = parser.parse_args()

    cache_path = Path(args.cache)
    if not cache_path.exists():
        print(f"缓存不存在（先跑 05_leakage_check_lmdb.py 填充）: {cache_path}", file=sys.stderr)
        return 1
    cache = json_load = __import__("json").loads(cache_path.read_text(encoding="utf-8"))

    pdbs = extract_pdbs(args.lmdb)

    rtk_hits: dict[str, list[str]] = defaultdict(list)
    fgfr_hits: dict[str, list[str]] = defaultdict(list)
    no_uniprot = 0
    for pdb in pdbs:
        accs = cache.get(pdb, [])
        if not accs:
            no_uniprot += 1
            continue
        for acc in accs:
            if acc in RTK_UNIPROT:
                rtk_hits[pdb].append(RTK_UNIPROT[acc])
            if acc in FGFR_UNIPROT:
                fgfr_hits[pdb].append(FGFR_UNIPROT[acc])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "kinase_member", "family"])
        for pdb, members in sorted(rtk_hits.items()):
            w.writerow([pdb, ";".join(sorted(set(members))), "RTK"])
        for pdb, members in sorted(fgfr_hits.items()):
            w.writerow([pdb, ";".join(sorted(set(members))), "FGFR"])

    print(f"总源 PDB: {len(pdbs)}；无 UniProt 归属（缓存未命中）: {no_uniprot}")
    print(f"命中 RTK 家族: {len(rtk_hits)} 个源 PDB；命中 FGFR 家族: {len(fgfr_hits)} 个源 PDB")
    for pdb, members in sorted(rtk_hits.items()):
        print(f"  RTK {pdb}: {sorted(set(members))}")
    for pdb, members in sorted(fgfr_hits.items()):
        print(f"  FGFR {pdb}: {sorted(set(members))}")
    print(f"清单: {args.out}")
    print("提示: RTK 口袋占比 = 训练集中隐式激酶药效团记忆的上界估计，论文 Discussion 需显式讨论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
