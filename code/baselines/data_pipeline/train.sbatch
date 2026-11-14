#!/bin/bash
# 通用训练模板（P1 起用；按需复制改名）
# 用法: cp deploy/slurm/train.sbatch my_train.sbatch 并按需改 MODEL/GPUS/CMD
#SBATCH --gpus=2
#SBATCH -p gpu
#SBATCH -J train_<MODEL>
#SBATCH -o /data/home/$USER/run/logs/%j.out
#SBATCH -e /data/home/$USER/run/logs/%j.err
#SBATCH -t 2880
set -euo pipefail

MODEL="${MODEL:-targetdiff}"     # targetdiff | fgfr2 | diffsbdd | ...
SEED="${SEED:-0}"
GPUS="${SLURM_GPUS_ON_NODE:-2}"

ENV_TAR=~/run/envs/targetdiff.tar.gz
RT_DIR="${TMPDIR:-$HOME/run/envs/rt}"
mkdir -p "$RT_DIR"
tar -xzf "$ENV_TAR" -C "$RT_DIR"
set +u
source "$RT_DIR/bin/activate"
set -u

# 离线自检
python -c "import torch; assert torch.cuda.is_available()" || exit 1
[ -d ~/run/data/crossdocked_v1.1_rmsd1.0_pocket10 ] || { echo "缺数据"; exit 1; }

echo "=== 训练入口占位：P1 torch 2.x 适配后接入真实命令 ==="
echo "python -m torch.distributed.launch --nproc_per_node=$GPUS baselines/$MODEL/train.py --seed $SEED"
echo "注意: dataloader workers 设 4–8（该集群 GPU 每卡仅 8 核 CPU）"
