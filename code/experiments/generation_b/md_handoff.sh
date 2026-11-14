#!/usr/bin/env bash
# MD 让位握手：等 MD（pid $1）退出（或超时 3.5h 兜底）后 SIGCONT 生成进程 $2
LOG=famdiff_b/md_handoff.log
end=$((SECONDS+12600))
while kill -0 $1 2>/dev/null && [ $SECONDS -lt $end ]; do sleep 30; done
sleep 60
kill -CONT $2 2>/dev/null
echo "$(date "+%F %T") CONT -> $2 (md_alive=$(kill -0 $1 2>/dev/null && echo yes || echo no), waited=${SECONDS}s)" >> $LOG
