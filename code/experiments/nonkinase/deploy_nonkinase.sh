#!/bin/bash
# Mac 侧部署（参数=可用的 ssh 主机别名）：上传部署包 → 远端 setsid nohup 启动
set -e
H=$1
KIT="$(cd "$(dirname "$0")" && pwd)"
ssh -o ConnectTimeout=10 "$H" 'mkdir -p ~/famdiff_nonkinase/logs ~/famdiff_nonkinase/results ~/famdiff_nonkinase/tmp'
scp -q -o ConnectTimeout=10 "$KIT/1BTY.pdb" "$KIT/1EVE.pdb" "$KIT/nonkinase_dock.py" \
    "$KIT/prep_receptors.py" "$KIT/run_nonkinase.sh" "$H:~/famdiff_nonkinase/"
ssh -o ConnectTimeout=10 "$H" 'cd ~/famdiff_nonkinase && setsid nohup bash run_nonkinase.sh > run.log 2>&1 < /dev/null & echo "deployed pid=$!"'
echo "$(date) deployed to $H"
