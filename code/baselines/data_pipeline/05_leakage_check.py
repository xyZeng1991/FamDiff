#!/usr/bin/env python3
"""FGFR 家族条目级泄漏检查（G1 门禁产出）。

检查 CrossDocked2020 口袋（index.pkl）中每个口袋的源 PDB 是否属于
FGFR1(P11362)/FGFR2(P21802)/FGFR3(P22607)/FGFR4(P22455)，输出条目级清单
leakage_fgfr.csv，供训练集剔除与双报告使用。

用法: python deploy/05_leakage_check.py --index <crossdocked_v1.1_rmsd1.0/index.pkl> \
      --out leakage_fgfr.csv [--check-similar 0.9]
"""
import argparse
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import requests

FGFR_UNIPROT = {"P11362": "FGFR1", "P21802": "FGFR2", "P22607": "FGFR3", "P22455": "FGFR4"}
# RCSB GraphQL: 查询条目的 polymer entity 的 UniProt accession
QUERY = """
{{
  entry(entry_id: "{pdb}") {{
    rcsb_id
    polymer_entities {{
      rcsb_polymer_entity_container_identifiers {{
        reference_sequence_identifiers {{ database_accession database_name }}
      }}
    }}
  }}
}}
"""
URL = "https://data.rcsb.org/graphql?query="


def uniprots_of_pdb(pdb: str, cache: dict) -> list[str]:
    if pdb in cache:
        return cache[pdb]
    r = requests.get(URL + QUERY.format(pdb=pdb), timeout=60)
    accs = []
    if r.status_code == 200:
        data = r.json()
        for ent in data.get("data", {}).get("entry", {}).get("polymer_entities", []):
            ids = (ent.get("rcsb_polymer_entity_container_identifiers") or {}).get(
                "reference_sequence_identifiers", []
            )
            for i in ids:
                if i.get("database_name") == "UniProt":
                    accs.append(i["database_accession"])
    cache[pdb] = accs
    return accs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", default="leakage_fgfr.csv")
    args = parser.parse_args()

    index_path = Path(args.index)
    if not index_path.exists():
        print(f"index 不存在: {index_path}", file=sys.stderr)
        return 1

    # TargetDiff clean_crossdocked.py 的 index.pkl: {data_key: [ligand, protein, ...]}
    with open(index_path, "rb") as f:
        index = pickle.load(f)

    # 口袋蛋白文件名形如 <PDBID>_<chain>_rec.pdb 或含 PDB ID 前缀
    pdb_hits: dict[str, list[str]] = defaultdict(list)
    cache: dict[str, list[str]] = {}
    total = 0
    for key, value in index.items():
        # value 结构因版本而异，取所有 str 字段找 PDB ID
        parts = [key]
        if isinstance(value, (list, tuple)):
            parts += [v for v in value if isinstance(v, str)]
        pdb = None
        for p in parts:
            head = p.split("_")[0].split(".")[0]
            if len(head) == 4 and head[0].isdigit():
                pdb = head
                break
        if pdb is None:
            continue
        total += 1
        for acc in uniprots_of_pdb(pdb, cache):
            if acc in FGFR_UNIPROT:
                pdb_hits[pdb].append(FGFR_UNIPROT[acc])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "fgfr_member(s)", "pocket_count_source"])
        for pdb, members in sorted(pdb_hits.items()):
            w.writerow([pdb, ";".join(sorted(set(members))), ""])

    print(f"总口袋条目: {total}")
    print(f"命中 FGFR 家族的源 PDB: {len(pdb_hits)} 个")
    for pdb, members in sorted(pdb_hits.items()):
        print(f"  {pdb}: {sorted(set(members))}")
    print(f"清单已写入: {args.out}")
    print("后续: 按清单从训练集剔除全部命中条目 -> 双报告（剔除前后指标对比）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
