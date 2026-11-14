# targetdiff vendor 补丁镜像

超算 `~/run/vendor/targetdiff/` 部署实例的补丁**版本控制主本**。vendor 树本身不入 git，此处为唯一可追溯源。

## train_diffusion.py（2026-08-23 resume 补丁）

- **问题**：原版无断点续训；SLURM 24h 墙钟使 max_iters=1M 的训练截断在 ~55–58 万 iter 且无法恢复。
- **改动**：
  1. 新增 `--resume_ckpt`：`torch.load(..., weights_only=False)`（torch≥2.6 默认 weights_only=True 会因 ckpt 内嵌 OmegaConf config 而失败）恢复 model/optimizer/scheduler/iteration/best_loss；
  2. 训练循环起点改为 `start_iter+1`；
  3. best-val 保存 dict 增加 `'best_loss'` 键，续训时恢复 best 基线。
- **部署位置**：`~/run/vendor/targetdiff/scripts/train_diffusion.py`（原版备份 `.pre_resume_20260823`）。
- **取舍声明**：续训重播种 RNG，dataloader 顺序与不间断运行不逐位一致；G2 为容差判据（Vina 均值偏差 <10%、有效性偏差 <5pp），可接受。

## 07b_p1_train_resume.sbatch

续训作业脚本。env：`SEED` / `RESUME_DIR`（含 checkpoints/ 的运行目录）/ `LEG`（代数，默认 2）。
自动取 `$RESUME_DIR/checkpoints/` 最新 .pt 续训，输出到新目录 tag=`fgfr2_full_s<SEED>_leg<LEG>`。

标准用法（父作业结束后自动触发）：

```bash
SEED=2021 LEG=2 RESUME_DIR=/data/home/$USER/run/vendor/targetdiff/logs_diffusion_full/<run_dir> \
  sbatch --dependency=afterany:<prev_job_id> deploy/slurm/07b_p1_train_resume.sbatch
```

## 当前挂载（leg2）

| leg2 作业 | 种子 | 依赖 | 父作业 |
|---|---|---|---|
| 1462781 | 2021 | afterany | 1461644 |
| 1462782 | 2022 | afterany | 1461775 |
| 1462783 | 2023 | afterany | 1461776 |

leg2 结束后若仍未达 1M iter，以 leg2 新目录为 RESUME_DIR 同法挂 leg3。
