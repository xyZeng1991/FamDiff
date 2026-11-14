#!/bin/bash
: "${GPU_HOST:?set GPU_HOST to the GPU machine ssh alias}"
# Mac 侧：等本地 SDF 就绪(.complete) + 远程节点可达 → 部署 baseline KDE 重对接 → DONE 拉回。20h 上限。
KIT="$(cd "$(dirname "$0")" && pwd)"
LOG="$KIT/poll.log"
SDFROOT=./baseline_kde_sdf
FIRED=0
SECONDS=0
while [ $SECONDS -lt 72000 ]; do
  if [ -f "$SDFROOT/.complete" ] && ssh -o ConnectTimeout=10 -o BatchMode=yes "$GPU_HOST" true 2>/dev/null; then
    if [ $FIRED -eq 0 ]; then
      ssh -o ConnectTimeout=15 "$GPU_HOST" 'mkdir -p ~/famdiff_nonkinase/logs ~/famdiff_nonkinase/baseline_kde_sdf' 2>/dev/null
      scp -q -o ConnectTimeout=15 "$KIT/baseline_kde_dock.py" "$KIT/run_bk.sh" "$GPU_HOST":'~/famdiff_nonkinase/' 2>/dev/null
      scp -q -o ConnectTimeout=15 -r "$SDFROOT"/p2mol "$SDFROOT"/flowr "$SDFROOT"/diffsbdd "$GPU_HOST":'~/famdiff_nonkinase/baseline_kde_sdf/' 2>/dev/null
      ssh -o ConnectTimeout=15 "$GPU_HOST" 'cd ~/famdiff_nonkinase && setsid nohup bash run_bk.sh > bk_run.log 2>&1 < /dev/null & echo fired' 2>/dev/null
      FIRED=1; echo "$(date) baseline-kde fired" >> "$LOG"
    fi
    if ssh -o ConnectTimeout=15 "$GPU_HOST" 'test -f ~/famdiff_nonkinase/BK_DONE.txt' 2>/dev/null; then
      scp -q -o ConnectTimeout=15 "$GPU_HOST":~/famdiff_nonkinase/results/baseline_kde_*.csv' "$KIT/results/" 2>/dev/null
      echo "$(date) baseline-kde results pulled ($(ls "$KIT/results"/baseline_kde_*.csv 2>/dev/null | wc -l | tr -d ' ') files)" >> "$LOG"
      exit 0
    fi
  fi
  sleep 300
done
echo "$(date) baseline-kde watch timeout" >> "$LOG"
