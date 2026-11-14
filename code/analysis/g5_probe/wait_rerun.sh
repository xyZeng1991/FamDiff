#!/usr/bin/env bash
# 阻塞等待 T2pb/T3pb 重跑结束, 打印日志尾部与产物清单
R=data/g5/probe_results/rerun_T2pb_T3pb
while pgrep -f "python3 run_probes.py" >/dev/null 2>&1; do sleep 15; done
echo "=== run.log tail ==="
tail -60 "$R/run.log"
echo "=== files ==="
ls -la "$R"
