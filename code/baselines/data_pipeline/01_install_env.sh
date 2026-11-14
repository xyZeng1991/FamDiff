#!/usr/bin/env bash
# P1 科研软件环境安装（服务器，Blackwell 架构 GPU 版）
# 关键变化：Blackwell（sm_120）不支持 CUDA 11.x —— TargetDiff 官方环境（py3.8+torch1.13+CUDA11.6）不可用。
# 统一升级：Python >=3.10 + PyTorch >=2.6 + CUDA 12.8；基线代码需 torch 2.x 适配。
# 前提: 已装 miniforge/mamba；nvidia-smi 可用；驱动 >=570（CUDA 12.8 要求）。
set -euo pipefail

# ---- 1. 训练环境（targetdiff，python 3.11 + torch 2.6+/cu128）----
if ! conda env list | grep -q "targetdiff"; then
  mamba create -n targetdiff python=3.11 -y
fi
# conda activate targetdiff
# pip install torch --index-url https://download.pytorch.org/whl/cu128        # torch>=2.6
# pip install torch_geometric torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.6.0+cu128.html
# pip install rdkit openbabel easydict pyyaml python-lmdb tensorboard meeko==0.5 pdb2pqr vina==1.2.2
# pip install git+https://github.com/Valdes-Tresanco-MS/AutoDockTools_py3
# 基线代码 torch 2.x 适配点（P1 任务）：_ext 编译、scatter_ API、torch.clamp 语义、旧版 torch-geometric 数据对象

# ---- 2. 对接与评估工具（dock，python 3.11）----
if ! conda env list | grep -q "dock"; then
  mamba create -n dock python=3.11 -y
fi
# conda activate dock
# pip install vina==1.2.2 meeko pdb2pqr posebusters rdkit pandas
# mamba install -c conda-forge gnina gromacs xtb -y
# pip install git+https://github.com/Valdes-Tresanco-MS/AutoDockTools_py3

# ---- 3. 己方模型环境（fgfr2，python 3.11 + cu128）----
# mamba create -n fgfr2 python=3.11 -y
# conda activate fgfr2
# pip install torch --index-url https://download.pytorch.org/whl/cu128
# pip install torch_geometric rdkit openbabel easydict pyyaml

echo "模板脚本：按服务器实际驱动/CUDA 版本取消注释执行。"
echo "版本 pin：torch>=2.6 + cu128（Blackwell）；vina==1.2.2；posebusters 最新；GNINA 仅决策树第二级需要。"
echo "验证: python -c 'import torch; print(torch.cuda.get_device_capability())'  # 应输出 (12, 0)"
