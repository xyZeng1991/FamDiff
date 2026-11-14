#!/usr/bin/env bash
#
#   ① generate：32 个真 FGFR2 口袋（train LMDB 侧）× 50 分子 × 单 normal 条件
#      （family_idx=fgfr2，负锚 FAMILIES[k%3]，seed 2021，batch 12，num_steps 默认
#      ——全部与 day_c 生成口径一致）
#   ② 碎率探针门（probe_frag 阈值 0.5，day_c 同款）+ verify（sanitize/口袋系核对）
#      不满载 16 核），协议=day_c_dock_seq.py 协议（ex=4 n_poses=5 score minimize）
#   ④ 合并 normal.csv + 摘要 + DONE/STATUS.txt
#
# 断点续跑：直接重跑本脚本（generate 跳过已满口袋；dock 跳过 SEQ_DONE 分片；
#   与并行任务互不触碰）。
# 用法：nohup bash run_all.sh > /dev/null 2>&1 &
#       tail -f famdiff_b/gen.log
set -uo pipefail

export FGFR2_VENDOR_ROOT=data/vendor/targetdiff
export NEG_LMDB_PATH=data/p2_neg_staging/raw_processed_final.lmdb
export FGFR2_ANNO_CSV=data/g5/anno/anno_master.csv
export OBABEL_BIN=data/b1/envs/dock/bin/obabel
export PYTHONUNBUFFERED=1

ROOT=famdiff_b
PY=~/miniconda3/envs/targetdiff/bin/python
GEN=$ROOT/gen_fgfr2.py
DOCKSEQ=$ROOT/dock_seq.py
PROBE=code/experiments/probe_frag.py
CKPT=data/b1/runs/b1_s2021/train_contrastive_v4_b1_s2021_2026_10_06__04_02_53_b1/checkpoints/latest.pt
NEG_LABELS=data/p2_neg_staging/raw/neg_labels.json
DOCK=$ROOT/dock
T_START=$(date '+%F %T')

mkdir -p "$DOCK" "$ROOT/tmp/dock"
LOG=$ROOT/gen.log
exec > >(tee -a "$LOG") 2>&1
echo "================ FAMDIFF_B start $(date '+%F %T') ================"
echo "ckpt=$CKPT"

for f in "$PY" "$GEN" "$DOCKSEQ" "$PROBE" "$CKPT" "$NEG_LMDB_PATH" "$NEG_LABELS" \
         "$FGFR2_ANNO_CSV" "$OBABEL_BIN" "$ROOT/pockets.json"; do
  [ -e "$f" ] || { echo "FATAL: 缺件 $f"; exit 2; }
done

# ================================================================① generate
echo "[1/4] generate：32 FGFR2 口袋 × 50 分子（normal 条件，seed 2021，batch 12）"
"$PY" "$GEN" generate --ckpt "$CKPT" --pockets-json "$ROOT/pockets.json" \
  --out "$ROOT" --num-mols 50 --batch-size 12 --device cuda:0 --seed 2021 \
  --neg-labels "$NEG_LABELS" || { echo "FATAL: generate 失败"; exit 2; }

# ================================================================② 探针 + verify
echo "[2/4] 碎率探针（阈值 0.5）+ verify（sanitize/口袋系）"
"$PY" "$PROBE" "$ROOT" normal 0.5 || { echo "FATAL: probe alarm (fragment rate > 0.5) -- abort before docking"; exit 6; }
"$PY" "$GEN" verify --ckpt "$CKPT" --pockets-json "$ROOT/pockets.json" --root "$ROOT" || \
  echo "WARN: verify 非零退出（见 verify.json verdict）"

# ================================================================③ dock 四受体
echo "[3/4] dock：4 独立单进程分片（normal × FGFR1/2/3/4，vina cpu=2 ×4=8 核）"
for R in FGFR1 FGFR2 FGFR3 FGFR4; do
  L="$DOCK/normal_${R}.log"
  if grep -q "SEQ_DONE" "$L" 2>/dev/null; then
    echo "      normal/$R 已 SEQ_DONE，跳过"; continue
  fi
  if pgrep -u "$(whoami)" -f "famdiff_b/dock_seq.py --group normal --receptor $R " >/dev/null 2>&1; then
    echo "      normal/$R 已在跑，仅监督"; continue
  fi
  nohup "$PY" "$DOCKSEQ" --group normal --receptor "$R" \
    --sdf-root "$ROOT" --out "$DOCK/normal_${R}.csv" --vina-cpu 2 \
    > "$L" 2>&1 &
  echo "      launched normal/$R (pid $!)"
  sleep 2
done
echo "      监督中（每 5min 检查，全部分片 SEQ_DONE 后合并）..."
while pgrep -u "$(whoami)" -f "famdiff_b/dock_seq.py --group" >/dev/null 2>&1; do
  sleep 300
  echo "      [$(date '+%T')] still docking: $(pgrep -u "$(whoami)" -f 'famdiff_b/dock_seq.py --group' | wc -l | tr -d ' ') shards"
done
DOCKFAIL=0
for R in FGFR1 FGFR2 FGFR3 FGFR4; do
  grep -q "SEQ_DONE" "$DOCK/normal_${R}.log" 2>/dev/null || {
    echo "FATAL: 分片 normal/$R 未完成（日志无 SEQ_DONE）——查 $DOCK/normal_${R}.log 后重跑本脚本续接"; DOCKFAIL=1; }
done
[ "$DOCKFAIL" = "0" ] || exit 5

# ================================================================④ 合并 + 摘要 + STATUS
echo "[4/4] 合并 CSV（4 受体 → normal.csv）+ 摘要 + STATUS"
DOCK="$DOCK" ROOT="$ROOT" T_START="$T_START" "$PY" <<'PYEOF'
import csv, json, os, statistics, time
d = os.environ["DOCK"]; root = os.environ["ROOT"]; t_start = os.environ["T_START"]
seen, rows, ligs = set(), [], set()
for r in ("FGFR1", "FGFR2", "FGFR3", "FGFR4"):
    with open(os.path.join(d, "normal_%s.csv" % r), newline="") as f:
        for row in csv.reader(f):
            if not row or row[0] == "ligand":
                continue
            key = (row[0], row[1])
            if key in seen:
                continue
            seen.add(key); ligs.add(row[0]); rows.append(row)
out = os.path.join(d, "normal.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ligand", "receptor", "dock_e", "score", "minimize"])
    w.writerows(rows)
n_ok = sum(1 for r in rows if len(r) >= 5 and r[3] != "")
print("[merge] normal: ligands=%d 去重行=%d 带score行=%d → %s" % (len(ligs), len(rows), n_ok, out))

# 摘要（每受体 score/minimize 中位数——供论文 B 实验快速比对 day_c normal 组）
summary = {}
for r in ("FGFR1", "FGFR2", "FGFR3", "FGFR4"):
    sc = [float(x[3]) for x in rows if len(x) >= 5 and x[1] == r and x[3] != ""]
    mn = [float(x[4]) for x in rows if len(x) >= 5 and x[1] == r and x[4] != ""]
    summary[r] = {"n_scored": len(sc),
                  "score_median": round(statistics.median(sc), 3) if sc else None,
                  "minimize_median": round(statistics.median(mn), 3) if mn else None}
print("[summary] %s" % json.dumps(summary))

pk = json.load(open(os.path.join(root, "pockets.json")))
man = json.load(open(os.path.join(root, "manifest_normal.json")))
verify = {}
try:
    verify = json.load(open(os.path.join(root, "verify.json")))
except FileNotFoundError:
    pass
status = {
    "experiment": "B: FamDiff-label (B1) generation on real FGFR2 pockets + 4-FGFR panel docking",
    "ckpt": man.get("ckpt"),
    "started": t_start, "finished": time.strftime("%F %T"),
    "protocol": {"seed": man.get("seed"), "num_mols": man.get("num_mols"),
                 "num_pockets": man.get("num_pockets"), "batch_size": 12,
                 "family_idx": "fgfr2=1 (real label)", "neg_anchor": "FAMILIES[k%3]=FGFR1/FGFR3/FGFR4 (day_c normal)",
                 "dock": "day_c_dock_seq.py 逐字（obabel gasteiger; vina ex=4 n_poses=5 cpu=2; score/minimize 列; frozen boxes; rec=rec/FGFR*.pdbqt）"},
    "pockets": {"n": len(pk["pockets"]),
                "distinct_pdb": pk["meta"]["distinct_pdb"],
                "n_fgfr2_candidates": pk["meta"]["n_fgfr2_candidates"],
                "list": [{"k": p["pocket_idx"], "pdb": p["source_pdb"],
                          "uniprot": p["uniprot"], "subset_pos": p["subset_pos"],
                          "lmdb_key": p["lmdb_key"]} for p in pk["pockets"]]},
    "generation": {"n_entries": len(man["entries"]),
                   "n_generated": sum(e["n_generated"] for e in man["entries"]),
                   "n_reconstructed": sum(e["n_reconstructed"] for e in man["entries"]),
                   "n_recon_fail": sum(e["n_recon_fail"] for e in man["entries"])},
    "verify": {k: verify.get(k) for k in ("n_records", "n_sanitized", "n_sanitize_fail",
                                            "centroid_offset_max_a", "min_prot_lig_dist_a", "verdict")},
    "dock": {"merged_csv": out, "n_ligands": len(ligs), "n_rows": len(rows), "n_scored": n_ok,
             "per_receptor": summary},
    "logs": {"gen": os.path.join(root, "gen.log"),
             "dock": [os.path.join(d, "normal_%s.log" % r) for r in ("FGFR1", "FGFR2", "FGFR3", "FGFR4")]},
}
with open(os.path.join(root, "STATUS.txt"), "w") as f:
    json.dump(status, f, indent=1, ensure_ascii=False)
open(os.path.join(root, "DONE"), "w").write(time.strftime("%F %T") + "\n")
print("[status] STATUS.txt + DONE 写出完毕")
PYEOF
RC=$?
echo "================ FAMDIFF_B FINISHED rc=$RC $(date '+%F %T') ================"
exit "$RC"
