#!/usr/bin/env python3
"""CrossDocked 口袋提取（复用 TargetDiff scripts/data_preparation/extract_pockets.py）。

前提:
  conda activate targetdiff
  已运行 clean_crossdocked.py 生成 index.pkl
用法: python deploy/04_extract_pockets.py --targetdiff <targetdiff代码路径> \
      --source <crossdocked_v1.1_rmsd1.0> --dest <..._pocket10>
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targetdiff", required=True, help="vendor/targetdiff 路径")
    parser.add_argument("--source", required=True)
    parser.add_argument("--dest", required=True)
    args = parser.parse_args()

    script = Path(args.targetdiff) / "scripts/data_preparation/extract_pockets.py"
    if not script.exists():
        print(f"extract_pockets.py 不存在: {script}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(script), "--source", args.source, "--dest", args.dest]
    print("执行:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
