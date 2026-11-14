#!/usr/bin/env bash
# 正式运行看门狗: results.json 出现 或 运行进程消失 -> exit 0(唤醒); 否则 exit 1(继续等)
R=data/g5/probe_results
if [ -f "$R/results.json" ]; then exit 0; fi
if ! pgrep -f "python3 run_probes.py" >/dev/null 2>&1; then exit 0; fi
exit 1
