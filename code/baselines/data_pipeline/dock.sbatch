#!/bin/bash
# 通用对接模板（P4 起用；vina score/min/dock 三模式 + 重对接校验）
# CPU 密集，捎带 1 卡（GPU 分区不接受纯 CPU 作业）
#SBATCH --gpus=1
#SBATCH -p gpu_5090
#SBATCH -J dock
#SBATCH -o /data/home/$USER/run/logs/%j.out
#SBATCH -e /data/home/$USER/run/logs/%j.err
#SBATCH -t 1440
set -euo pipefail

ENV_TAR=~/run/envs/dock.tar.gz
RT_DIR="${TMPDIR:-$HOME/run/envs/rt}"
mkdir -p "$RT_DIR"
tar -xzf "$ENV_TAR" -C "$RT_DIR"
set +u
source "$RT_DIR/bin/activate"
set -u

python -c "import vina, posebusters, rdkit" || exit 1
echo "=== 对接入口占位：P4 接入 FGFR2/FGFR1/3/4 四口袋 Sel_norm 打分管线 ==="
echo "注意: 输出 poses + csv；PoseBusters 双轨（原始 vs 优化后）"
