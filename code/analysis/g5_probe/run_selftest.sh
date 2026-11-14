#!/usr/bin/env bash
# 自测包装: 退出码写文件(规避 Windows 外层对 $? 的提前展开)
set -u
cd "$(dirname "$0")"
MPLBACKEND=Agg python3 test_synthetic.py
RC=$?
echo "$RC" > data/g5/probe_results/selftest.rc
exit "$RC"
