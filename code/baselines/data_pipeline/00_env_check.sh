#!/usr/bin/env bash
# P0 服务器环境核验（计划书附录 D：GPU 卡数/磁盘/外网/基础工具）
# 用法: bash deploy/00_env_check.sh | tee env_check_report.txt
set -u

echo "=== 1. GPU ==="
nvidia-smi || echo "[无 nvidia-smi]"

echo ""
echo "=== 2. 磁盘 ==="
df -h

echo ""
echo "=== 3. 网络连通性（RCSB / CrossDocked 源 / PyPI）==="
curl -sI --max-time 20 https://files.rcsb.org/download/8SWE.cif | head -n 1 || echo "[RCSB 不可达]"
curl -sI --max-time 20 https://bits.csb.pitt.edu/files/crossdock2020/ | head -n 1 || echo "[CrossDocked 源不可达]"
curl -sI --max-time 20 https://pypi.org/simple/ | head -n 1 || echo "[PyPI 不可达]"

echo ""
echo "=== 4. 基础工具 ==="
for t in python3 python git curl wget; do
  command -v $t >/dev/null 2>&1 && echo "$t: $(command -v $t)" || echo "$t: [缺失]"
done
python3 --version 2>/dev/null || true

echo ""
echo "=== 5. 建议目录 ==="
echo "数据目录: \$HOME/data (CrossDocked 约 50GB+ 需求)"
echo "代码目录: \$HOME/fgfr2 (this repository's public clone)"
echo "vendor 目录: \$HOME/vendor (6 个基线代码 + 18 个 PDB 结构, 从 Windows scp)"
