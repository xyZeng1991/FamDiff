#!/usr/bin/env python3
"""RCSB 批量下载 PDB/mmCIF + REST 元数据（服务器重下用；Windows 已预下载 18 个）。

用法: python deploy/03_fetch_pdbs.py [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import requests

IDS = {
    "fgfr2": ["8SWE", "2PVF", "2PSQ", "8STG", "8W2X", "8W38", "8W3B", "8W3D", "7KIA", "7KIE", "2PWL", "8U1F"],
    "fgfr1": ["5EW8", "4V04", "3RHX"],
    "fgfr3": ["4K33"],
    "fgfr4": ["4QQT", "6V9C"],
}

FILES_URL = "https://files.rcsb.org/download/{pdb}.{fmt}"
ENTRY_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="vendor/pdb")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    failures = []
    for family, ids in IDS.items():
        for pdb in ids:
            for fmt in ("pdb", "cif"):
                dest = out / f"{pdb}.{fmt}"
                if dest.exists() and dest.stat().st_size > 10000:
                    continue
                r = requests.get(FILES_URL.format(pdb=pdb, fmt=fmt), timeout=120)
                if r.status_code == 200:
                    dest.write_bytes(r.content)
                    print(f"{pdb}.{fmt} ok ({len(r.content)} bytes)")
                elif fmt == "cif":
                    failures.append(pdb)
                    print(f"{pdb}.{fmt} FAILED {r.status_code}")
            meta = out / f"{pdb}.json"
            if not meta.exists():
                r = requests.get(ENTRY_URL.format(pdb=pdb), timeout=60)
                if r.status_code == 200:
                    meta.write_text(json.dumps(r.json(), indent=2), encoding="utf-8")
    if failures:
        print("cif failures:", failures, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
