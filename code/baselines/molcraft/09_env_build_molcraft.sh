#!/usr/bin/env bash
# Step 9：MolCRAFT 环境构建（py3.11 + torch 2.7 + cu128，适配 Blackwell/sm_120）
# 官方 docker/environment.yml 为 torch1.12+cu116 冻结全量导出（含 ambertools 等无关包），
# 此处按核心依赖精简重制：BFN 训练需 torch/PyG 四件套/lightning2.0.8/rdkit/einops。
# 用法: 登录节点 nohup bash deploy/slurm/09_env_build_molcraft.sh > <log> 2>&1 &
set -uo pipefail

source "$HOME/run/miniforge3/etc/profile.d/conda.sh" 2>/dev/null || source "$HOME/run/miniforge3/bin/activate"
MAMBA="$HOME/run/miniforge3/bin/mamba"
ENVS=~/run/envs
mkdir -p "$ENVS"

if ! conda env list | grep -q "^molcraft "; then
  "$MAMBA" create -n molcraft python=3.11 -y
fi
conda activate molcraft

pip install "torch==2.7.0+cu128" --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ \
  || pip install "torch==2.7.0+cu128" --index-url https://download.pytorch.org/whl/cu128

pip install torch_scatter torch_sparse torch_cluster torch_geometric \
  -f https://data.pyg.org/whl/torch-2.7.0+cu128.html

pip install "pytorch-lightning==2.0.8" rdkit einops easydict yacs \
  tensorboard tqdm scipy pandas numpy joblib pyyaml

python -c "import torch, torch_scatter, torch_geometric, rdkit; print('molcraft cpu-import ok', torch.__version__)"

echo ""
echo "=== molcraft 环境构建完成。下一步: train_bfn.py torch2.x 适配 + GPU 快速验证 ==="
