#!/bin/bash
: "${GPU_HOST:?set GPU_HOST to the GPU machine ssh alias}"
: "${GPU_HOST_LAN:?set GPU_HOST_LAN to the LAN alias}"
# 本地侧轮询：GPU 机一通就自动部署非激酶对照；最长等 20h。
KIT="$(cd "$(dirname "$0")" && pwd)"
LOG="$KIT/poll.log"
HOST_OK=""
SECONDS=0
while [ $SECONDS -lt 72000 ]; do
  for H in "$GPU_HOST_LAN" "$GPU_HOST"; do
    if ssh -o ConnectTimeout=8 -o BatchMode=yes "$H" true 2>/dev/null; then
      HOST_OK="$H"; break 2
    fi
  done
  sleep 120
done
if [ -z "$HOST_OK" ]; then
  echo "$(date) GIVE-UP: GPU machine unreachable for 20h" >> "$LOG"; exit 1
fi
echo "$(date) GPU machine reachable via $HOST_OK" >> "$LOG"
bash "$KIT/deploy_nonkinase.sh" "$HOST_OK" >> "$LOG" 2>&1
echo "poll_and_deploy done"
