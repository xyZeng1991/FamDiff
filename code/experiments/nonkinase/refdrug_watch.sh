#!/bin/bash
: "${GPU_HOST:?set GPU_HOST to the GPU machine ssh alias}"
# Mac 侧：远程节点一通就部署 4 参考药对接（几分钟任务，不排队），DONE 即拉回结果。12h 上限。
KIT="$(cd "$(dirname "$0")" && pwd)"
LOG="$KIT/poll.log"
FIRED=0
SECONDS=0
while [ $SECONDS -lt 43200 ]; do
  if ssh -o ConnectTimeout=10 -o BatchMode=yes "$GPU_HOST" true 2>/dev/null; then
    if [ $FIRED -eq 0 ]; then
      ssh -o ConnectTimeout=10 "$GPU_HOST" 'mkdir -p ~/famdiff_refdrug' 2>/dev/null
      scp -q -o ConnectTimeout=10 "$KIT/refdrugs.sdf" "$KIT/refdrug_dock.py" "$GPU_HOST":'~/famdiff_refdrug/' 2>/dev/null
      ssh -o ConnectTimeout=10 "$GPU_HOST" 'cd ~/famdiff_refdrug && OBABEL_BIN=~/miniconda3/envs/molop/bin/obabel setsid nohup python3 refdrug_dock.py > run.log 2>&1 < /dev/null & echo fired' 2>/dev/null
      FIRED=1; echo "$(date) refdrug job fired" >> "$LOG"
    fi
    if ssh -o ConnectTimeout=10 "$GPU_HOST" 'test -f ~/famdiff_refdrug/DONE.txt' 2>/dev/null; then
      mkdir -p "$KIT/results"
      scp -q -o ConnectTimeout=10 "$GPU_HOST":~/famdiff_refdrug/results/*.csv' "$KIT/results/" 2>/dev/null
      scp -q -o ConnectTimeout=10 "$GPU_HOST":~/famdiff_refdrug/run.log' "$KIT/results/" 2>/dev/null
      echo "$(date) refdrug results pulled ($(ls "$KIT/results"/refdrug_*.csv 2>/dev/null | wc -l | tr -d ' ') files)" >> "$LOG"
      exit 0
    fi
  fi
  sleep 120
done
echo "$(date) refdrug watch timeout (12h)" >> "$LOG"
