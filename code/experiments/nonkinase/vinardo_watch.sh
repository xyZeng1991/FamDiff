#!/bin/bash
: "${GPU_HOST:?set GPU_HOST to the GPU machine ssh alias}"
# Mac 侧：远程节点可达→部署 vinardo 稳健性任务（等非激酶收尾后跑 fd_label/armc22 ×FGFR2 各800 + 4参考药）→拉回。14h 上限。
KIT="$(cd "$(dirname "$0")" && pwd)"
LOG="$KIT/poll.log"
FIRED=0
SECONDS=0
while [ $SECONDS -lt 50400 ]; do
  if ssh -o ConnectTimeout=10 -o BatchMode=yes "$GPU_HOST" true 2>/dev/null; then
    if [ $FIRED -eq 0 ]; then
      scp -q -o ConnectTimeout=10 "$KIT/vinardo_dock.py" "$KIT/run_vinardo.sh" "$GPU_HOST":'~/famdiff_nonkinase/' 2>/dev/null
      ssh -o ConnectTimeout=10 "$GPU_HOST" 'cd ~/famdiff_nonkinase && setsid nohup bash run_vinardo.sh > vinardo_run.log 2>&1 < /dev/null & echo fired' 2>/dev/null
      FIRED=1; echo "$(date) vinardo chain fired" >> "$LOG"
    fi
    if ssh -o ConnectTimeout=10 "$GPU_HOST" 'test -f ~/famdiff_nonkinase/VINARDO_DONE.txt' 2>/dev/null; then
      scp -q -o ConnectTimeout=10 "$GPU_HOST":~/famdiff_nonkinase/results/vinardo_*.csv' "$KIT/results/" 2>/dev/null
      echo "$(date) vinardo results pulled ($(ls "$KIT/results"/vinardo_*.csv 2>/dev/null | wc -l | tr -d ' ') files)" >> "$LOG"
      exit 0
    fi
  fi
  sleep 300
done
echo "$(date) vinardo watch timeout" >> "$LOG"
