#!/usr/bin/env python3
"""FGFR 条目级泄漏检查——通道一（TargetDiff-format single-file lmdb）版 v2。

lmdb key = 整数索引（b'0'..b'99998'）；value = pickle dict；
protein_filename 形如 '3HAO_CUPMC_1_172_0/4hvr_A_rec_1yfy_3ha_lig_tt_min_0_pocket10.pdb'，
PDB ID = 第二个路径段的 4 位小写 ID。
UniProt 归属用 RCSB GraphQL 批量接口 entries(entry_ids=[...])（100 个/请求），
结果写入 JSON 缓存，可断点续跑。

用法: python deploy/05_leakage_check_lmdb.py --lmdb <processed_final.lmdb> \
        --out leakage_fgfr.csv --cache pdb_uniprot_cache.json
"""
import argparse
import csv
import json
import pickle
import re
import sys
import time
from pathlib import Path

import lmdb
import requests

FGFR_UNIPROT = {"P11362": "FGFR1", "P21802": "FGFR2", "P22607": "FGFR3", "P22455": "FGFR4"}
# RCSB GraphQL 对高频批量请求会限流（实测 50-ID/0.5s 持续请求会触发 rate-limit 停滞）。
# 为在限流窗口内稳健续跑：缩小批次、加大批间间隔、指数退避重试、连续失败时整体退避。
BATCH = 20
BATCH_SLEEP = 3.0          # 批间固定间隔（秒），降低持续请求速率
RETRY_TRIES = 5            # 单批最大重试次数
RETRY_BACKOFF = 6.0        # 重试退避基数（秒），attempt n 等待 RETRY_BACKOFF * (attempt+1)
MAX_CONSECUTIVE_FAIL = 8   # 连续失败批数阈值，超过则整体退避 MAX_CONSECUTIVE_SLEEP 秒
MAX_CONSECUTIVE_SLEEP = 300.0  # 连续失败整体退避（秒）：RCSB 限流窗口可达数分钟，需足够长以等窗口复位
URL = "https://data.rcsb.org/graphql?query="
NAME_RE = re.compile(r"/([0-9][a-z0-9]{3})_[^/]*\.pdb$")

QUERY_BATCH = (
    "{ entries(entry_ids: %s) { rcsb_id polymer_entities { "
    "rcsb_polymer_entity_container_identifiers { reference_sequence_identifiers { "
    "database_accession database_name } } } } }"
)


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


def query_batch(ids: list[str], cache: dict, tries: int = RETRY_TRIES) -> bool:
    q = QUERY_BATCH % json.dumps([i.upper() for i in ids])
    for attempt in range(tries):
        try:
            r = requests.get(URL + q, timeout=60)
            if r.status_code != 200:
                time.sleep(RETRY_BACKOFF * (attempt + 1))
                continue
            data = r.json()
            entries = data.get("data", {}).get("entries") or []
            for ent in entries:
                if not isinstance(ent, dict):
                    continue
                rid = (ent.get("rcsb_id") or "").lower()
                if not rid:
                    continue
                accs = []
                for pe in ent.get("polymer_entities") or []:
                    if not isinstance(pe, dict):
                        continue
                    cid = pe.get("rcsb_polymer_entity_container_identifiers") or {}
                    for ref in cid.get("reference_sequence_identifiers") or []:
                        if not isinstance(ref, dict):
                            continue
                        if ref.get("database_name") == "UniProt":
                            acc = ref.get("database_accession")
                            if acc:
                                accs.append(acc)
                cache[rid] = accs
            return True
        except Exception:  # noqa: BLE001
            time.sleep(RETRY_BACKOFF * (attempt + 1))
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lmdb", required=True)
    parser.add_argument("--out", default="leakage_fgfr.csv")
    parser.add_argument("--cache", default="pdb_uniprot_cache.json")
    args = parser.parse_args()

    pdbs = extract_pdbs(args.lmdb)

    cache: dict[str, list[str]] = {}
    cache_path = Path(args.cache)
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    todo = [p for p in pdbs if p not in cache]
    print(f"待查询 PDB: {len(todo)}（缓存已命中 {len(pdbs) - len(todo)}）")
    failed = []
    consec_fail = 0
    for i in range(0, len(todo), BATCH):
        chunk = todo[i : i + BATCH]
        ok = query_batch(chunk, cache)
        if not ok:
            failed.extend(chunk)
            consec_fail += 1
            if consec_fail >= MAX_CONSECUTIVE_FAIL:
                print(f"  连续 {consec_fail} 批失败，整体退避 {MAX_CONSECUTIVE_SLEEP}s 后再试")
                time.sleep(MAX_CONSECUTIVE_SLEEP)
                consec_fail = 0
        else:
            consec_fail = 0
        if (i // BATCH + 1) % 20 == 0 or i + BATCH >= len(todo):
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"  进度 {min(i + BATCH, len(todo))}/{len(todo)}，缓存已存")
        time.sleep(BATCH_SLEEP)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    for rnd in range(2):
        if not failed:
            break
        print(f"第 {rnd + 1} 轮补查失败项: {len(failed)} 个")
        still = []
        for i in range(0, len(failed), BATCH):
            chunk = failed[i : i + BATCH]
            if not query_batch(chunk, cache):
                still.extend(chunk)
            time.sleep(1.0)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        failed = still
    if failed:
        print(f"警告: {len(failed)} 个 PDB 查询失败（未缓存，可重跑续补）")

    hits: dict[str, list[str]] = {}
    for pdb in sorted(pdbs):
        for acc in cache.get(pdb, []):
            if acc in FGFR_UNIPROT:
                hits.setdefault(pdb, []).append(FGFR_UNIPROT[acc])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "fgfr_member(s)"])
        for pdb, members in sorted(hits.items()):
            w.writerow([pdb, ";".join(sorted(set(members)))])

    print(f"命中 FGFR 家族的 PDB: {len(hits)} 个")
    for pdb, members in sorted(hits.items()):
        print(f"  {pdb}: {sorted(set(members))}")
    print(f"清单已写入: {args.out}")
    print("后续: 按清单从训练集剔除全部命中条目 -> 双报告")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
