#!/bin/bash
: "${GPU_HOST:?set GPU_HOST to the GPU machine ssh alias}"
# Mac 侧过夜收集器：远程节点一通就检查，redock 完成拉 Table 3 终值，nonkinase 完成拉结果。14h 上限。
KIT="$(cd "$(dirname "$0")" && pwd)"
DEST_R=../../../data/redock
DEST_N="$KIT/results"
mkdir -p "$DEST_R" "$DEST_N"
SECONDS=0
while [ $SECONDS -lt 50400 ]; do
  if ssh -o ConnectTimeout=12 -o BatchMode=yes "$GPU_HOST" true 2>/dev/null; then
    ST=$(ssh -o ConnectTimeout=12 "$GPU_HOST" 'if [ -f ~/famdiff_redock/DONE.txt ] || ! pgrep -f "dock_redock[.]py" >/dev/null; then echo R; fi; if [ -f ~/famdiff_nonkinase/DONE.txt ]; then echo N; fi' 2>/dev/null)
    if echo "$ST" | grep -q R && [ ! -f "$DEST_R/.complete" ]; then
      scp -q "$GPU_HOST":'~/famdiff_redock/results/*.csv' "$DEST_R/" 2>/dev/null \
        && touch "$DEST_R/.complete" && echo "$(date) redock CSVs pulled ($(ls "$DEST_R"/*.csv | wc -l | tr -d ' ') files)" >> "$KIT/poll.log"
    fi
    if echo "$ST" | grep -q N && [ ! -f "$DEST_N/.complete" ]; then
      scp -q "$GPU_HOST":'~/famdiff_nonkinase/results/*.csv' "$DEST_N/" 2>/dev/null
      scp -q "$GPU_HOST":'~/famdiff_nonkinase/run.log' "$DEST_N/" 2>/dev/null
      touch "$DEST_N/.complete" && echo "$(date) nonkinase CSVs pulled ($(ls "$DEST_N"/*.csv 2>/dev/null | wc -l | tr -d ' ') files)" >> "$KIT/poll.log"
    fi
    if [ -f "$DEST_R/.complete" ] && [ -f "$DEST_N/.complete" ]; then
      echo "$(date) collector done" >> "$KIT/poll.log"; exit 0
    fi
  fi
  sleep 300
done
echo "$(date) collector timeout (14h)" >> "$KIT/poll.log"
