#!/usr/bin/env python3
"""Kinome 级同源口袋审查（R4 修订要求 / G1 门禁）。

两步：
1) 统计 CrossDocked2020 口袋中受体酪氨酸激酶（RTK）家族口袋占比，
   输出 kinome_rtk_pockets.csv（源 PDB、激酶成员）；
2) 若本机装有 TM-align（二进制名 TMalign 或 USalign），对 FGFR2 口袋与
   代表同源激酶口袋（VEGFR2/PDGFRA/KIT/FLT3/CSF1R 等）做结构相似度
   评估，输出 TM-score 表。

用法:
  python deploy/07_kinome_check.py --index <index.pkl> \
      --pocket-dir <crossdocked_v1.1_rmsd1.0_pocket10> \
      --fgfr2-pocket <8SWE口袋pdb> \
      --out kinome_rtk_pockets.csv [--tmalign /path/to/TMalign]
"""
import argparse
import csv
import pickle
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import requests

# 代表性 RTK 及代表口袋（按 R4 攻击面：VEGFR/PDGFR/KIT/FLT3/CSF1R）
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
    parser.add_argument("--index", required=True, help="clean_crossdocked.py 生成的 index.pkl")
    parser.add_argument("--pocket-dir", required=True, help="口袋 PDB 目录（用于相似度评估）")
    parser.add_argument("--fgfr2-pocket", default=None, help="FGFR2 参考口袋 PDB（如 8SWE 口袋）")
    parser.add_argument("--tmalign", default=None, help="TM-align 二进制路径（可选）")
    parser.add_argument("--out", default=KINOME_REPORT)
    args = parser.parse_args()

    index_path = Path(args.index)
    if not index_path.exists():
        print(f"index 不存在: {index_path}", file=sys.stderr)
        return 1

    with open(index_path, "rb") as f:
        index = pickle.load(f)

    cache: dict[str, list[str]] = {}
    rtk_hits: dict[str, list[str]] = defaultdict(list)
    fgfr_hits: dict[str, list[str]] = defaultdict(list)
    total = 0
    for key, value in index.items():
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

    print(f"总口袋条目: {total}")
    print(f"命中 RTK 家族: {len(rtk_hits)} 个源 PDB；命中 FGFR 家族: {len(fgfr_hits)} 个源 PDB")
    print(f"清单: {args.out}")
    print("提示: RTK 口袋占比 = 训练集中隐式激酶药效团记忆的上界估计，论文 Discussion 需显式讨论。")

    # 可选: TM-align 结构相似度（FGFR2 参考口袋 vs 代表 RTK 口袋）
    if args.tmalign and args.fgfr2_pocket:
        ref = Path(args.fgfr2_pocket)
        pocket_dir = Path(args.pocket_dir)
        if not ref.exists():
            print(f"FGFR2 参考口袋不存在: {ref}", file=sys.stderr)
            return 2
        print("\n=== TM-align 相似度（FGFR2 参考 vs 代表 RTK 口袋）===")
        candidates = []
        for pdb in rtk_hits:
            for f in pocket_dir.glob(f"{pdb}*"):
                candidates.append(f)
                break
        for cand in sorted(candidates)[:20]:
            try:
                r = subprocess.run(
                    [args.tmalign, str(ref), str(cand)],
                    capture_output=True, text=True, timeout=120,
                )
                lines = r.stdout.splitlines()
                tm = [l for l in lines if l.startswith("TM-score") and "d0" not in l]
                print(f"{cand.name}: {'; '.join(t.strip() for t in tm[:2]) or '解析失败'}")
            except Exception as e:  # noqa: BLE001
                print(f"{cand.name}: 失败 {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
