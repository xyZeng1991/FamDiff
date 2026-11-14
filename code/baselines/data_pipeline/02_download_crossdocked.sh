#!/usr/bin/env bash
# CrossDocked2020 v1.1 下载（服务器；原始数据约 50GB，只跑一次）
# 来源: https://bits.csb.pitt.edu/files/crossdock2020/（Francoeur et al., JCIM 2020）
# TargetDiff 官方流程: clean_crossdocked.py -> extract_pockets.py -> split_pl_dataset.py
set -euo pipefail

DATA_DIR="${1:-$HOME/data}"
mkdir -p "$DATA_DIR/CrossDocked2020"

echo "=== 下载 CrossDocked2020 v1.1 到 $DATA_DIR/CrossDocked2020 ==="
# 官方链接文件清单（首次运行时确认文件名；README 引用该目录）：
#   crossdock2020.tgz  (主数据包)
cd "$DATA_DIR/CrossDocked2020"
wget -c --no-check-certificate https://bits.csb.pitt.edu/files/crossdock2020/crossdock2020.tgz

echo "=== 校验大小后解压（约 50GB，磁盘空间需 >= 120GB）==="
ls -lh crossdock2020.tgz
tar -xzf crossdock2020.tgz

echo "下载完成。下一步:"
echo "  conda activate targetdiff"
echo "  python scripts/data_preparation/clean_crossdocked.py --source $DATA_DIR/CrossDocked2020 --dest $DATA_DIR/crossdocked_v1.1_rmsd1.0 --rmsd_thr 1.0"
echo "  python scripts/data_preparation/extract_pockets.py --source $DATA_DIR/crossdocked_v1.1_rmsd1.0 --dest $DATA_DIR/crossdocked_v1.1_rmsd1.0_pocket10"
echo "  python scripts/data_preparation/split_pl_dataset.py --path $DATA_DIR/crossdocked_v1.1_rmsd1.0_pocket10"
