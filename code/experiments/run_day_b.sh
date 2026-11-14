#!/usr/bin/env bash
# ============================================================================
# data/b1/run_day_b.sh —— B1（v4_b1 家族条件微调）Day B 启动脚本
# 布局注：historical deployment layout——下述路径为当时本地部署布局，随仓仅作部署记录，复现前请替换为本机环境。
# 写于 2026-10-05；GPU 一空（memory <1500MiB 且 util <10%）即可人工执行。
#
# 四段结构：
#   ① GPU 空闲检查（不满足 → "GPU 被占，退出"，exit 3）
#   ② 快速验证腿：200 iters，knob_diag_freq 50，碎率探针前置检查
#   ③ 正式微调腿：nohup 后台，20k iters 起步，tensorboard 自动记录
#   ④ 状态查询命令（注释）
#
# 数据/产物（全部 Day B 已验证）：
#   主库 lmdb   data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb
#   split       data/split_v4b1_g5_s20260921.pt（三断言 PASS，train FGFR=654）
#   负口袋      data/p2_neg_staging/raw_processed_final.lmdb（857 条，集群取回）
#   neg_labels  data/p2_neg_staging/raw/neg_labels.json（991 条）
#   anno        data/g5/anno/anno_master.csv（G5 冻结）
#   warm ckpt   data/ckpt/warm_v4b1.pt（五断言 PASS，sha256 478e72ae…44c81）
#   配置        configs/train_contrastive_v4_b1_s2021.yml（绝对路径版）
#
# 用法：bash data/b1/run_day_b.sh          # 依次执行 ①→②→③
#       bash data/b1/run_day_b.sh --smoke-only   # 只跑 ①②（不启动正式微调）
#       bash data/b1/run_day_b.sh --formal-only   # 只跑 ①③（快速验证已过、直接正式）
# ============================================================================
set -uo pipefail

# ----------------------------------------------------------------环境变量（全部 export 在头部）
export CUBLAS_WORKSPACE_CONFIG=:4096:8            # cublas 确定性工作区（无害，冻结）
export FGFR2_VENDOR_ROOT=data/vendor/targetdiff   # vendor 树（纯 knn 语义纪律）
export NEG_LMDB_PATH=data/p2_neg_staging/raw_processed_final.lmdb  # config 内已绝对路径，此处双保险（sanity 等工具读 env）
export FGFR2_ANNO_CSV=data/g5/anno/anno_master.csv                          # 同上，双保险
# export CALIB_RESULT_JSON=<path/to/calib.json>  # 如需：仅 Day C sanity 生成侧用
#                                                 # （sanity_permutation_test_b1.py 的 calib 参数），训练腿不消费
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 16G贴墙分配器抖动对策(2026-10-06实测:15x减速->7.5k iters/h)

RUNROOT=data/b1
LOGDIR=$RUNROOT/logs
CFG=$RUNROOT/configs/train_contrastive_v4_b1_s2021.yml
WARM=data/ckpt/warm_v4b1.pt
PY=~/miniconda3/envs/targetdiff/bin/python
SMOKE_RUN=$RUNROOT/runs/smoke_v4b1
FORMAL_RUN=$RUNROOT/runs/b1_s2021
PROBE_FRAG=code/experiments/probe_frag.py

MODE=all
[ "${1:-}" = "--smoke-only" ] && MODE=smoke
[ "${1:-}" = "--formal-only" ] && MODE=formal

mkdir -p "$LOGDIR" "$RUNROOT/runs"
cd "$RUNROOT" || { echo "FATAL: $RUNROOT 不存在"; exit 2; }

# ================================================================① GPU 空闲检查
echo "[1/4] GPU 空闲检查（阈值：memory.used<1500MiB 且 util<10%）..."
read -r MEM USED_UTIL <<<"$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1 | tr ',' ' ')"
MEM=$(echo "$MEM" | tr -d ' ')
UTIL=$(echo "$USED_UTIL" | tr -d ' ')
echo "      memory.used=${MEM}MiB  util=${UTIL}%"
if [ "${MEM:-99999}" -lt 1500 ] && [ "${UTIL:-999}" -lt 10 ]; then
    echo "      GPU 空闲 → 继续"
else
    echo "      GPU 被占，退出（Windows 侧释放后重跑：关 CYLview20/浏览器加速/悬浮层，必要时重启；验收线 <1500MiB 且 util 个位数）"
    exit 3
fi

# 前置存在性检查（启动物料一件不缺才算过）
for f in "$CFG" "$WARM" "$NEG_LMDB_PATH" "$FGFR2_ANNO_CSV" \
         data/split_v4b1_g5_s20260921.pt \
         data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb; do
    [ -f "$f" ] || { echo "      FATAL: 缺物料 $f"; exit 2; }
done
echo "      物料齐（config/warm/neg/anno/split/lmdb）"

# ================================================================② 快速验证腿（200 iters）
if [ "$MODE" != "formal" ]; then
    echo "[2/4] 快速验证腿：200 iters，knob_diag_freq 50（4 次旋钮读数）..."
    # 碎率探针前置检查（照 code/experiments/probe_frag.py 语义：生成侧 done.json 碎率哨兵；
    # 训练腿不产 done.json，此处仅确认探针在位可执行，Day C 生成后可直接调用）
    if [ -f "$PROBE_FRAG" ]; then
        "$PY" -m py_compile "$PROBE_FRAG" \
            && echo "      碎率探针前置检查 OK：$PROBE_FRAG（py_compile 通过；用法 python $PROBE_FRAG <root> <r1|r2> [thr=0.5]）" \
            || { echo "      碎率探针 py_compile FAIL（不阻断训练，Day C 前修复）"; }
    else
        echo "      WARNING: 碎率探针缺失 $PROBE_FRAG（不阻断训练，Day C 前补）"
    fi
    # 快速验证专用 config：仅改 knob_diag_freq 1000→50（其余与正式腿同一份 yml，单源）
    SMOKE_CFG=$RUNROOT/runs/_smoke_knob50.yml
    sed 's/knob_diag_freq: *1000/knob_diag_freq: 50/' "$CFG" > "$SMOKE_CFG"
    grep -v '^#' "$SMOKE_CFG" | grep -q "knob_diag_freq: 50" \
        || { echo "FATAL: 快速验证 config 生成失败（生效行 knob_diag_freq 未替换为 50）"; exit 2; }
    echo "      smoke cfg: $SMOKE_CFG"
    "$PY" fgfr2_model/train_contrastive_v4b1.py "$SMOKE_CFG" \
        --logdir "$SMOKE_RUN" --tag smoke --resume "$WARM" \
        --max-iters 200 --val-freq 200 --max-val-batches 25 \
        2>&1 | tee "$LOGDIR/b1_smoke_$(date +%Y%m%d_%H%M%S).log"
    SMOKE_RC=${PIPESTATUS[0]}
    if [ "$SMOKE_RC" -ne 0 ]; then
        echo "      快速验证 FAIL（rc=$SMOKE_RC）——不点正式火。看点：NaN / OOM / family_stats n_miss / loss 尖啸"
        exit 4
    fi
    echo "      快速验证 PASS。人工看点（快速验证判据，开正式火前过一眼）："
    echo "        a) [Train] loss 无 NaN、无持续尖啸（lr=5e-4 偏高风险，已归档风险记录）"
    echo "        b) [Validate] family_stats: n_miss_not_in_table 应≈0（anno 覆盖正常）"
    echo "        c) [Knob] 4 次读数：warm 起步≈0 属预期（FiLM/family_emb 零初始化恒等起步，"
    echo "           已归档风险记录——判读看 FiLM 离零后散度绝对值是否增长，勿以首测比值为准）"
    echo "        d) [Validate] Loss pos / v 量级与 v2 起步可比"
fi

# ================================================================③ 正式微调腿（nohup 后台，20k 起步）
if [ "$MODE" != "smoke" ]; then
    echo "[3/4] 正式微调腿：20k iters 起步，nohup 后台..."
    TS=$(date +%Y%m%d_%H%M%S)
    TRAIN_LOG="$LOGDIR/b1_train_$TS.log"
    # 续训检测：vendor get_new_logdir 语义 = 每次非 auto 启动在 $FORMAL_RUN 下建时间戳
    # 子目录，latest.pt 落在 $FORMAL_RUN/<stamp>/checkpoints/——扫最深一层，找到即续
    LATEST=$(ls -1t "$FORMAL_RUN"/*/checkpoints/latest.pt 2>/dev/null | head -1 || true)
    if [ -n "$LATEST" ] && [ -f "$LATEST" ]; then
        PREV_RUN_DIR=$(dirname "$(dirname "$LATEST")")
        LOGDIR_ARG="$PREV_RUN_DIR"; RESUME_ARG="auto"; RESUME_DESC="auto（续训 $LATEST）"
    else
        LOGDIR_ARG="$FORMAL_RUN"; RESUME_ARG="$WARM"; RESUME_DESC="warm_v4b1.pt（首轮）"
    fi
    echo "      resume=$RESUME_DESC | log=$TRAIN_LOG | tensorboard 自写 $LOGDIR_ARG/<stamp>/"
    nohup "$PY" fgfr2_model/train_contrastive_v4b1.py "$CFG" \
        --logdir "$LOGDIR_ARG" --tag b1 --resume "$RESUME_ARG" \
        --max-iters 20000 --val-freq 2000 --max-val-batches 500 \
        > "$TRAIN_LOG" 2>&1 &
    TPID=$!
    echo "$TPID" > "$RUNROOT/b1_train.pid"
    echo "      已启动：PID=$TPID（存 $RUNROOT/b1_train.pid）"
    sleep 15
    if kill -0 "$TPID" 2>/dev/null; then
        echo "      15s 后进程存活 ✓（若启动即崩，看 $TRAIN_LOG）"
    else
        echo "      WARNING: 进程 15s 内退出——查 $TRAIN_LOG"
    fi
fi

# ================================================================④ 状态查询（复制即用）
# 查训练日志尾部:      tail -f data/b1/logs/b1_train_*.log
# 查最新 run 目录:     ls -lt data/b1/runs/b1_s2021/ | head
# 查断点:              ls -l data/b1/runs/b1_s2021/checkpoints/latest.pt
# tensorboard:         ~/miniconda3/envs/targetdiff/bin/tensorboard --logdir data/b1/runs --port 6006 --bind_all
# GPU 状态:            /usr/lib/wsl/lib/nvidia-smi
# 停止训练（安全保存 latest.pt 后退出——SIGINT 触发 KeyboardInterrupt 分支）:
#                      kill -INT $(cat data/b1/b1_train.pid)
# 续训（脚本自动检测 latest.pt → --resume auto）:
#                      bash data/b1/run_day_b.sh --formal-only
# 训练时长参考（本地 GPU ~3k iters/h）：20k ≈ 6.7h + 10 次截断 validate（500 批 ≈ 3min/次）≈ 7.2h
echo "[4/4] Day B 启动流程完成（状态查询命令见脚本 ④ 段注释）"
