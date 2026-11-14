#!/usr/bin/env bash
# G5 正式探针运行启动器(setsid 脱离会话, 防 wsl.exe 退出杀后台)
set -u
cd "$(dirname "$0")"
OUT=data/g5/probe_results/rerun_T2pb_T3pb
mkdir -p "$OUT"
setsid nohup python3 run_probes.py \
  --data-dir data/g5 \
  --out-dir "$OUT" \
  --tasks T2pb,T3pb \
  --vectors-npy vectors/vectors_main.npy \
  --sidecar-csv vectors/sidecar.csv \
  --vectors-t4-npy vectors/vectors_t4.npy \
  --descriptors-csv vectors/descriptors.csv \
  --t2-labels-csv data/g5/anno/t2_labels.csv \
  --split-dir data/g5/anno \
  > "$OUT/run.log" 2>&1 < /dev/null &
echo $! > "$OUT/run.pid"
echo "launched pid $(cat "$OUT/run.pid")"
