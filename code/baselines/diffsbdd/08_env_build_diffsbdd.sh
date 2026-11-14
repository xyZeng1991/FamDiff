#!/usr/bin/env bash
# Step 8：DiffSBDD 环境构建（py3.11 + torch 2.7 + cu128，适配 RTX 5090/sm_120）
# 官方 environment.yaml 为 torch 2.0.1+cu118，5090 不支持 CUDA 11.x → 按 02_env_build.sh 已验证配方重制。
# 依赖对齐官方清单；wandb 在计算节点离线跑训练时须 export WANDB_MODE=disabled（由训练 sbatch 负责）。
# 用法: 登录节点 nohup bash deploy/slurm/08_env_build_diffsbdd.sh > <log> 2>&1 &
set -uo pipefail

source "$HOME/run/miniforge3/etc/profile.d/conda.sh" 2>/dev/null || source "$HOME/run/miniforge3/bin/activate"
MAMBA="$HOME/run/miniforge3/bin/mamba"
ENVS=~/run/envs
mkdir -p "$ENVS"

pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ 2>/dev/null || true

if ! conda env list | grep -q "^diffsbdd "; then
  "$MAMBA" create -n diffsbdd python=3.11 -y
fi
conda activate diffsbdd

# torch 必须 2.7.0+cu128（sm_120）；SJTU pytorch-wheels 是真镜像，失败回退官方
pip install "torch==2.7.0+cu128" --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ \
  || pip install "torch==2.7.0+cu128" --index-url https://download.pytorch.org/whl/cu128

# PyG 组件（torch_scatter 是 DiffSBDD 核心依赖；geometric 兜底其数据集工具类）
pip install torch_scatter torch_geometric \
  -f https://data.pyg.org/whl/torch-2.7.0+cu128.html

# 官方清单其余项（PL 锁 1.8.4 与原仓库语义一致；如与 torch2.7 冲突再评估升级）
pip install "pytorch-lightning==1.8.4" rdkit biopython imageio scipy networkx \
  pandas seaborn torchmetrics tqdm wandb joblib easydict pyyaml "protobuf==3.20.*"

# openbabel 走 conda-forge（中科大镜像）
"$MAMBA" install -n diffsbdd -y openbabel || echo "[warn] openbabel 安装失败，后续按需处理"

# 登录节点仅 CPU 导入快速验证（GPU 快速验证在计算节点作业做）
python -c "import torch, torch_scatter, rdkit; print('diffsbdd cpu-import ok', torch.__version__)"

echo ""
echo "=== diffsbdd 环境构建完成。下一步: GPU 快速验证 sbatch + train.py torch2.x 适配 ==="
