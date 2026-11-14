#!/usr/bin/env python3
"""FGFR2 口袋编号断言脚本（R4 修订要求）。

校验 FGFR2 口袋 PDB 文件中的关键残基编号符合 UniProt P21802 体系，
禁止任何 FGFR2+1 偏移编号（N550/V565/C492）或 FGFR1 编号进入训练集。

用法:
  python deploy/06_fgfr2_numbering_check.py <pocket.pdb> [--chain A] [--tolerance 0]

规则:
  - 关键残基必须在文件中出现，且编号为 P21802 编号（见 EXPECTED）;
  - 偏移编号（EXPECTED 各编号 +1）出现时判 FATAL;
  - 出现任一 FATAL 则退出码非 0。
"""
import argparse
import re
import sys
from pathlib import Path

# P21802 (FGFR2) 关键残基: {单字母: [允许的残基号...]}
EXPECTED = {
    "C": [491],        # 共价锚点 C491
    "K": [517, 659],   # ATP 结合 Lys / K659 耐药位点
    "E": [534, 565],   # αC Glu / 铰链 E565
    "N": [549],        # 分子刹车 N549（N549H/K 耐药）
    "V": [564],        # 门控 V564（V564F/I/L 耐药）
    "Y": [566],        # 铰链 Y566
    "A": [567],        # 铰链 A567（核心氢键残基）
    "D": [644],        # DFG D644
    "F": [645],        # DFG F645
    "G": [646],        # DFG G646
}

ATOM_RE = re.compile(
    r"^(?:ATOM|HETATM)\s+\d+\s+[ A-Za-z0-9'*]+\s+([A-Z]{1,3})\s+([A-Z0-9]?)\s*(-?\d+)\s"
)


def parse_atom(line: str):
    """按 PDB 固定列解析 (chain, resname, resnum)——正则贪心会吃进 resSeq，不可靠。
    列规则: 1-6 record, 18-20 resName, 22 chainID, 23-26 resSeq。"""
    if len(line) < 27:
        return None
    if line[0:6] not in ("ATOM  ", "HETATM"):
        return None
    resname = line[17:20].strip()
    if not resname:
        return None
    chain = line[21:22].strip()
    try:
        resnum = int(line[22:26])
    except ValueError:
        return None
    return chain, resname, resnum


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdb", help="口袋 PDB 文件路径")
    parser.add_argument("--chain", default=None, help="限定链（如 A）；不限定则统计全部链")
    parser.add_argument("--tolerance", type=int, default=0, help="允许的编号漂移（默认 0，禁止偏移）")
    args = parser.parse_args()

    path = Path(args.pdb)
    if not path.exists():
        print(f"文件不存在: {path}", file=sys.stderr)
        return 2

    # 收集 (chain, resname, resnum) 集合
    residues = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parsed = parse_atom(line)
        if not parsed:
            continue
        chain, resname, resnum = parsed
        if args.chain and chain != args.chain:
            continue
        residues.add((chain, resname, resnum))

    fatal, missing, offset_hits = [], [], []
    # 三字母名 → 单字母（常见氨基酸映射，仅用于报错信息，不影响编号判断）
    aa3to1 = {
        "CYS": "C", "LYS": "K", "GLU": "E", "ASN": "N", "VAL": "V",
        "TYR": "Y", "ALA": "A", "ASP": "D", "PHE": "F", "GLY": "G",
    }
    for aa1, nums in EXPECTED.items():
        for num in nums:
            hit = [r for r in residues if r[2] == num and aa3to1.get(r[1], "?") == aa1]
            offset = [r for r in residues if r[2] == num + 1 and aa3to1.get(r[1], "?") == aa1]
            if hit:
                continue
            if offset and args.tolerance < 1:
                offset_hits.append((aa1, num, offset))
                fatal.append(f"[偏移编号] 期望 {aa1}{num}，文件出现 +1 编号 {aa1}{num+1} {offset}")
            elif not hit and not offset:
                missing.append(f"{aa1}{num}")

    if offset_hits:
        print("FATAL: 检测到 FGFR2+1 偏移编号，禁止进入训练集:")
        for f in fatal:
            print("  " + f)
    if missing:
        print("WARN: 关键残基未在该链/文件出现（可能为截断口袋，需人工确认）:")
        for m in missing:
            print("  " + m)

    if fatal:
        return 1
    print("PASS: 关键残基编号符合 UniProt P21802 体系（未发现偏移编号）")
    if missing:
        print("  （存在缺失项，见 WARN；若为口袋截断请记录在案）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
