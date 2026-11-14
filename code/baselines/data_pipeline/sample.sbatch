#!/bin/bash
# 通用采样/生成模板（P2 起用）
#SBATCH --gpus=1
#SBATCH -p gpu
#SBATCH -J sample
#SBATCH -o /data/home/$USER/run/logs/%j.out
#SBATCH -e /data/home/$USER/run/logs/%j.err
#SBATCH -t 1440
set -euo pipefail

ENV_TAR=~/run/envs/targetdiff.tar.gz
RT_DIR="${TMPDIR:-$HOME/run/envs/rt}"
mkdir -p "$RT_DIR"
tar -xzf "$ENV_TAR" -C "$RT_DIR"
set +u
source "$RT_DIR/bin/activate"
set -u

python -c "import torch; assert torch.cuda.is_available()" || exit 1
echo "=== 采样入口占位：P2 接入 FGFR2 口袋条件采样，1000+/口袋，种子 ≥3 ==="
