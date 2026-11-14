#!/usr/bin/env bash
# ============================================================================
# data/b1/run_day_c.sh —— B1（v4_b1 家族条件）Day C 置换检验判定链·启动脚本
# 布局注：historical deployment layout——下述路径为当时本地部署布局，随仓仅作部署记录，复现前请替换为本机环境。
# 写于 2026-10-06；在 50k 微调完成（训练进程 PID 见 data/b1/b1_train.pid）、
# GPU 空闲后人工启动。
#
# 四段结构（①不过不启动，逐段可断点续跑）：
#   ① 等待/检查门：训练完成（latest.pt iteration ≥ 50000，或训练进程已不在
#      且 FORCE_DAY_C=1 强制确认）+ GPU 空闲（memory<1500MiB 且 util<10%）+
#      ckpt condition.version=4 断言（B1 sanity 只吃 v4 ckpt）
#      预估：等待期 0-20h（取决于训练进度）；检查本身 <2min（ckpt CPU 加载）
#   ② generate 两组：normal（真实 family_idx）vs permuted（同口袋置换家族标签，
#      错排保证非平凡）——32 测试口袋 × 50 分子 × 2 组，负锚点两组同锚
#      （FAMILIES[k%3]），单变量=家族标签；碎率探针 probe_frag 前置门
#      （B1 manifest→done.json 适配器后跑 code/experiments/probe_frag.py，
#      frag 率>0.5 中止—
#      预估：1-3h（本地 GPU，batch 25）
#   ③ dock 四受体：8 个**独立单进程** vina 分片（2 组 × FGFR1/2/3/4，各
#      vina cpu=2 = 16 核满载）——**禁 multiprocessing pool**（libvina futex
#      卡死纪律，参照集群 sanity_dock_seq.py 单进程模式抄改）；协议=M2.2 冻结
#      口径（obabel/gasteiger pdbqt → dock ex=8 n_poses=5 → best pose →
#      score → optimize）；盒参数 calib-frozen 硬编码（见
#      data/b1/scripts/day_c_dock_seq.py 头注释）；完成信号=各分片日志 SEQ_DONE
#      预估：4-10h@16核（~3200 分子 × 4 受体 = 12800 dock）
#   ④ evaluate：合并 CSV → Sel_norm 面板（μ/σ=data/calib/16_calib_result.json）
#      → 配对符号翻转置换检验（n_perm=10000，双侧 α=0.05）
#      → sanity_b1_report.json：p<0.05=PASS / 否则 FAIL（按中止规则停线，
#      不再外推扩散）
#      预估：<1min（CPU）
#
# 数据/产物（全部 Day C 部署产物已就位并 sha256 核对）：
#   训练 run   data/b1/runs/b1_s2021/train_contrastive_v4_b1_*_b1（取最新）
#   calib      data/calib/16_calib_result.json（源 data/g2_deliverables）
#   受体 pdbqt data/rec/FGFR{1,2,3,4}.pdbqt（armB/rec 协议冻结版拷贝）
#   受体 pdb   data/rec/4k33_rec.pdb + data/crossdocked_pocket10/<fam>/*.pdb
#   obabel     data/b1/envs/dock/bin/obabel 3.2.1（独立 conda 前缀，不碰 targetdiff）
#   vina/meeko targetdiff env 内 pip 装（vina 1.2.7 / meeko 0.6.1，见
#              data/b1/logs/ 环境记录）
#   neg 库     data/p2_neg_staging/raw_processed_final.lmdb（857 条）
#   neg 标注   data/p2_neg_staging/raw/neg_labels.json
#   anno       data/g5/anno/anno_master.csv（G5 冻结）
#   判定脚本   data/b1/fgfr2_model/scripts/sanity_permutation_test_b1.py（Day C 部署版）
#   dock 分片  data/b1/scripts/day_c_dock_seq.py
#
# 用法：
#   nohup bash data/b1/run_day_c.sh > /dev/null 2>&1 &   # 启动（输出 tee 到日志）
#   tail -f data/b1/logs/day_c_run.log                    # 盯进度
#   FORCE_DAY_C=1 bash data/b1/run_day_c.sh               # 训练进程不在且 iter<50k
#                                                         # 时强制用现有 latest.pt
# 退出码：0=判定 PASS / 1=判定 FAIL（evaluate 原样透传）/ 2=环境缺件 /
#         3=GPU 被占 / 4=训练未完成 / 5=dock 分片未全完成 / 6=碎率探针 ALARM
# 断点续跑：直接重跑本脚本（②跳过已满口袋，③跳过 SEQ_DONE 分片并 supervising
#         在跑分片，④幂等）。
# ============================================================================
set -uo pipefail

# ------------------------------------------------环境变量（头部集中，全部绝对路径）
export FGFR2_VENDOR_ROOT=data/vendor/targetdiff   # vendor 树（Day B/C=内部仓只读树，纯 knn 语义纪律）
export NEG_LMDB_PATH=data/p2_neg_staging/raw_processed_final.lmdb
export FGFR2_ANNO_CSV=data/g5/anno/anno_master.csv
export CALIB_RESULT_JSON=data/calib/16_calib_result.json
export OBABEL_BIN=data/b1/envs/dock/bin/obabel
export PYTHONUNBUFFERED=1

RUNROOT=data/b1
LOGDIR=$RUNROOT/logs
PY=~/miniconda3/envs/targetdiff/bin/python
SANITY=$RUNROOT/fgfr2_model/scripts/sanity_permutation_test_b1.py
DOCKSEQ=$RUNROOT/scripts/day_c_dock_seq.py
PROBE=code/experiments/probe_frag.py
CALIB=$CALIB_RESULT_JSON
NEG_LABELS=data/p2_neg_staging/raw/neg_labels.json
GEN=$RUNROOT/runs/day_c
DOCK=$GEN/dock
NSMI=/usr/lib/wsl/lib/nvidia-smi
MAX_ITER=50000
TRAIN_PID_FILE=$RUNROOT/b1_train.pid

mkdir -p "$LOGDIR" "$GEN" "$DOCK" "$RUNROOT/tmp/dock"
LOG="$LOGDIR/day_c_run.log"
exec > >(tee -a "$LOG") 2>&1
echo "================ DAY_C start $(date '+%F %T') ================"

# 训练 run 目录取最新（实际名形如 train_contrastive_v4_b1_s2021_2026_10_06__.._b1）
RUN_DIR=$(ls -dt "$RUNROOT"/runs/b1_s2021/train_contrastive_v4_b1_*_b1 2>/dev/null | head -1)
CKPT=$RUN_DIR/checkpoints/latest.pt

# ================================================================① 完成门 + GPU 门
echo "[1/4] 训练完成门 + GPU 空闲门（ckpt=$CKPT）"
for f in "$PY" "$SANITY" "$DOCKSEQ" "$PROBE" "$CALIB" "$NEG_LMDB_PATH" "$NEG_LABELS" "$FGFR2_ANNO_CSV" "$OBABEL_BIN" "$NSMI"; do
  [ -e "$f" ] || { echo "FATAL: 缺件 $f"; exit 2; }
done
[ -n "$RUN_DIR" ] && [ -e "$CKPT" ] || { echo "FATAL: 未找到训练 run/latest.pt（$RUN_DIR）"; exit 2; }

read_ckpt() {  # iteration / version / mode 三元组（CPU 加载，~1min）
  "$PY" - "$CKPT" <<'PYEOF'
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
cc = c.get("condition_config") or c.get("config", {}).get("condition", {}) or {}
print(c.get("iteration", -1), cc.get("version", 1), cc.get("mode", "?"))
PYEOF
}

while :; do
  ALIVE=0; kill -0 "$(cat "$TRAIN_PID_FILE" 2>/dev/null)" 2>/dev/null && ALIVE=1
  read -r ITER VMODE MOPT <<<"$(read_ckpt 2>/dev/null || echo '-1 ? ?')"
  echo "      train_alive=$ALIVE ckpt_iteration=$ITER condition.version=$VMODE mode=$MOPT ($(date '+%T'))"
  if [ "${ITER:-0}" -ge "$MAX_ITER" ]; then
    [ "$VMODE" = "4" ] && [ "$MOPT" = "contrastive" ] || {
      echo "FATAL: ckpt condition=$MOPT v$VMODE——B1 sanity 需要 contrastive/version=4"; exit 2; }
    echo "      训练已完成（iteration=$ITER ≥ $MAX_ITER）"; break
  fi
  if [ "$ALIVE" = "0" ]; then
    if [ "${FORCE_DAY_C:-0}" = "1" ]; then
      echo "      WARN: 训练进程不在且 iteration=$ITER<$MAX_ITER——FORCE_DAY_C=1，用现有 ckpt 继续"; break
    fi
    echo "FATAL: 训练进程不在且 iteration=$ITER<$MAX_ITER（训练中断？）——确认后 FORCE_DAY_C=1 重跑"; exit 4
  fi
  sleep 600
done

echo "      GPU 空闲门（memory.used<1500MiB 且 util<10%）..."
GPUWAIT=0
while :; do
  read -r MEM UTIL <<<"$("$NSMI" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1 | tr ',' ' ')"
  MEM=$(echo "$MEM" | tr -d ' '); UTIL=$(echo "$UTIL" | tr -d ' ')
  if [ "${MEM:-99999}" -lt 1500 ] && [ "${UTIL:-999}" -lt 10 ]; then
    echo "      GPU 空闲（${MEM}MiB / ${UTIL}%）"; break
  fi
  GPUWAIT=$((GPUWAIT + 1)); [ "$GPUWAIT" -gt 120 ] && { echo "FATAL: GPU 2h 未释放（${MEM}MiB）"; exit 3; }
  sleep 60
done

# ================================================================② generate 两组
echo "[2/4] sanity generate（32 口袋 × 50 分子 × {normal,permuted}，seed 2021）"
cd "$RUNROOT" || exit 2
"$PY" "$SANITY" generate \
  --ckpt "$CKPT" --out "$GEN" \
  --neg_lmdb "$NEG_LMDB_PATH" --neg_labels "$NEG_LABELS" \
  --num_pockets 32 --num_mols 50 --batch_size 25 \
  --device cuda:0 --seed 2021 || { echo "FATAL: generate 失败"; exit 2; }

echo "      碎率探针前置（manifest→done.json 适配 + probe_frag，阈值 0.5）"
GEN="$GEN" "$PY" <<'PYEOF'
import json, os
gen = os.environ["GEN"]
man = json.load(open(os.path.join(gen, "manifest.json")))
for e in man["entries"]:
    d = os.path.join(gen, e["condition"], "pocket_%03d" % e["pocket_id"])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "done.json"), "w") as f:
        # B1 sanity 无独立碎片过滤级：n_frag_filtered ← n_recon_fail（重建失败
        # 率即碎片率的上界代理；阈值口径与 probe_frag 默认一致）
        json.dump({"n_generated": e["n_generated"], "n_valid": e["n_reconstructed"],
                   "n_frag_filtered": e["n_recon_fail"], "n_recon_fail": e["n_recon_fail"]}, f)
print("[probe-adapter] done.json written: %d entries" % len(man["entries"]))
PYEOF
for G in normal permuted; do
  "$PY" "$PROBE" "$GEN" "$G" 0.5 || { echo "FATAL: PROBE_$G ALARM（碎率>0.5）——中止，不进入 dock"; exit 6; }
done

# ================================================================③ dock 四受体
echo "[3/4] dock：8 独立单进程分片（2 组 × FGFR1/2/3/4，vina cpu=2 ×8 = 16 核）"
for G in normal permuted; do
  for R in FGFR1 FGFR2 FGFR3 FGFR4; do
    L="$DOCK/${G}_${R}.log"
    if grep -q "SEQ_DONE" "$L" 2>/dev/null; then
      echo "      $G/$R 已 SEQ_DONE，跳过"; continue
    fi
    if pgrep -u "$(whoami)" -f "day_c_dock_seq.py --group $G --receptor $R " >/dev/null 2>&1; then
      echo "      $G/$R 已在跑，仅监督"; continue
    fi
    nohup "$PY" "$DOCKSEQ" --group "$G" --receptor "$R" \
      --sdf-root "$GEN" --out "$DOCK/${G}_${R}.csv" --vina-cpu 2 \
      > "$L" 2>&1 &
    echo "      launched $G/$R (pid $!)"
    sleep 2
  done
done
echo "      监督中（每 5min 检查一次，全部分片 SEQ_DONE 后进入合并）..."
while pgrep -u "$(whoami)" -f "day_c_dock_seq.py --group" >/dev/null 2>&1; do
  sleep 300
  echo "      [$(date '+%T')] still docking: $(pgrep -u "$(whoami)" -f 'day_c_dock_seq.py --group' | wc -l | tr -d ' ') shards"
done
DOCKFAIL=0
for G in normal permuted; do
  for R in FGFR1 FGFR2 FGFR3 FGFR4; do
    grep -q "SEQ_DONE" "$DOCK/${G}_${R}.log" 2>/dev/null || {
      echo "FATAL: 分片 $G/$R 未完成（日志无 SEQ_DONE）——查 $DOCK/${G}_${R}.log 后重跑本脚本续接"; DOCKFAIL=1; }
  done
done
[ "$DOCKFAIL" = "0" ] || exit 5

echo "      合并 CSV（4 受体 × 2 组 → normal.csv / permuted.csv）"
DOCK="$DOCK" "$PY" <<'PYEOF'
import csv, os
d = os.environ["DOCK"]
for g in ("normal", "permuted"):
    seen, rows, ligs = set(), [], set()
    for r in ("FGFR1", "FGFR2", "FGFR3", "FGFR4"):
        with open(os.path.join(d, "%s_%s.csv" % (g, r)), newline="") as f:
            for row in csv.reader(f):
                if not row or row[0] == "ligand":
                    continue
                key = (row[0], row[1])          # 去重键=(ligand, receptor)——同一
                if key in seen:                 # 配体在四个受体各有一行，不能按
                    continue                    # ligand 单键去重（会吞掉后三个受体）
                seen.add(key)
                ligs.add(row[0])
                rows.append(row)
    out = os.path.join(d, "%s.csv" % g)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ligand", "receptor", "dock_e", "score", "minimize"])
        w.writerows(rows)
    n_ok = sum(1 for r in rows if len(r) >= 5 and r[3] != "")
    print("[merge] %s: ligands=%d 去重行=%d 带score行=%d → %s" % (g, len(ligs), len(rows), n_ok, out))
PYEOF

# ================================================================④ evaluate 判定
echo "[4/4] evaluate：Sel_norm 面板 + 配对置换检验（α=0.05, n_perm=10000）"
"$PY" "$SANITY" evaluate \
  --normal "$DOCK/normal.csv" --permuted "$DOCK/permuted.csv" \
  --calib "$CALIB" --score_col score --n_perm 10000 --alpha 0.05 --seed 2021 \
  --out "$GEN/sanity_b1_report.json"
RC=$?
if [ "$RC" = "0" ]; then
  echo "================ DAY_C RESULT: PASS（p<0.05）report=$GEN/sanity_b1_report.json ================"
elif [ -f "$GEN/sanity_b1_report.json" ]; then
  echo "================ DAY_C RESULT: FAIL（p≥0.05，rc=$RC）report=$GEN/sanity_b1_report.json —— 按中止规则停线，不再扩散 ================"
else
  echo "================ DAY_C CRASH（rc=$RC 且无 report 文件）——查上方 traceback ================"
fi
exit "$RC"
