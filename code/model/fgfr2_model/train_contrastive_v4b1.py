# fgfr2_model/train_contrastive_v4b1.py
#
# STATUS (v4_b1, 2026-10-04)
# works: 本文件 = train_contrastive.py（v3 版）的 B1 修改版：训练循环/断点/验证/
#   OOM 兜底结构逐行复用（09-02 集群 12h + v1 两段续训实证）；B1 改动集中四处：
#   ① 模型/数据集 import 换 v4b1 模块；② get_diffusion_loss 透传 family_idx=
#   batch.family_idx（PyG collate 逐图标量 → (B,) long；**不透传 = B1 静默退化
#   为 v2**，故本文件必须随 B1 交付）；③ knob_diag 换 family_knob_probe（置换
#   对象=家族标签本身）；④ validate 周期打印 family_stats（join 覆盖率监控）
# known issues: 训练 env 必须为 targetdiff conda，且 FGFR2_VENDOR_ROOT 指向纯 torch
#   knn 回退版 vendor 树（vendor_shadow_armB；knn 语义与生成/采样期一致）；
#   16G 显存起步 batch 4 × accum 2（config 实际值，有效 batch 同为 8），K=min(3,B-1)=1
# Addition: --max-val-batches validation truncation (monitoring path only;
#   G5 split test=33390 全量 validate ~1.6h 的操作性修正；训练数学/断点/OOM 兜底
#   逐行不动；详见参数 help）
# unverified assumptions: family_knob_div 增长判据（末值>5×首值且>0.1Å，v3 旋钮
#   同刻度）——首个 B1 快速验证给出实测分布
#
# 用途：B1 显式家族标签条件微调训练入口（P2 方案 §4/§6：L = L_diff + λ_neg·L_neg，
#   λ_neg 0 起步 warmup 5k iter 线性升至 0.1——§3.4；断点续训）。
#   微调起点 = warm_start_from_vendor.py 产出的 warm ckpt（vendor 380000.pt 本体
#   + 零初始化新分支）：
#     python fgfr2_model/train_contrastive_v4b1.py fgfr2_model/configs/train_contrastive_v4_b1_s2021.yml \
#         --logdir runs/contrastive_v4_b1_s2021 --tag b1 --resume <warm_start.pt>
#   续训：同上 + --resume auto --logdir <已存在 run 目录>
#
#   训练循环结构复用 vendor scripts/train_diffusion.py（薄封装：import 其工具
#   模块 utils.misc / utils.train / utils.transforms / datasets.get_dataset，
#   不复制 vendor 文件、不改 vendor 目录）。
#
#   与 vendor 训练脚本的差异：
#     1. 数据：TriplePocketDataset 包装（三元组 + 困难负样本加权 + family_idx）；
#     2. 模型：ContrastiveScoreModel v4_b1（v2 机制 + 显式家族 embedding）；
#     3. 损失：L_diff + λ_neg(it)·L_neg；日志含 z_pos/z_neg/L_neg 分量；
#     4. 断点续训：latest.pt 周期保存（ckpt_freq）+ KeyboardInterrupt 安全退出
#        + --resume <ckpt|auto>（auto = 在 --logdir 指定的已有 run 目录找 latest.pt）；
#     5. B1 旋钮连通性诊断：每 train.knob_diag_freq（默认 1000）iter 记录
#        同批次真实 vs 置换 family_idx 的前向输出散度 family_knob_div（mean‖Δx̂₀‖，
#        Å）——v1/v2/v3 三代旁路失效的散度≈0，家族分支接通应随训练显著增长；
#        knob_mode=neg 退回 v3 负条件旋钮（对照用）；
#     6. OOM 兜底：训练循环一次 CUDA OOM 自动 batch 减半重建 iterator（仅一次）。

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.utils.tensorboard
from torch.nn.utils import clip_grad_norm_
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose

# 脚本直接运行（python fgfr2_model/train_contrastive_v4b1.py）时保证 fgfr2_model 可导入
_SYS_PARENT = str(Path(__file__).resolve().parents[1])
if _SYS_PARENT not in sys.path:
    sys.path.insert(0, _SYS_PARENT)

import fgfr2_model  # noqa: E402
from fgfr2_model import ensure_vendor_on_path  # noqa: E402

ensure_vendor_on_path()

import utils.misc as misc  # noqa: E402  (vendor)
import utils.train as utils_train  # noqa: E402  (vendor)
import utils.transforms as trans  # noqa: E402  (vendor)
from datasets import get_dataset  # noqa: E402  (vendor)
from datasets.pl_data import FOLLOW_BATCH  # noqa: E402  (vendor)

from fgfr2_model.contrastive_model_v4b1 import (  # noqa: E402
    ContrastiveScoreModel,
    family_knob_probe,
)
from fgfr2_model.energy_head import lambda_neg_schedule  # noqa: E402
from fgfr2_model.triple_dataset_v4b1 import NEG_FOLLOW_BATCH, TriplePocketDataset  # noqa: E402
from fgfr2_model.v3_context import knob_connectivity_probe  # noqa: E402


def build_triple_subsets(config, transform, logger):
    """主库（vendor get_dataset 复用）→ train/test 子集 → TriplePocketDataset 包装（B1 版）。"""
    dataset, subsets = get_dataset(config=config.data, transform=transform)
    cond_cfg = config.condition

    neg_lmdb = cond_cfg.get("neg_lmdb", None) or os.environ.get("NEG_LMDB_PATH")
    neg_labels = cond_cfg.get("neg_labels", "neg_labels.json")
    neg_weight = {"F1": float(cond_cfg.get("neg_weight_F1", 2.0))}
    max_prot_atoms = cond_cfg.get("max_neg_prot_atoms", None)
    anno_csv = cond_cfg.get("anno_csv", None) or os.environ.get("FGFR2_ANNO_CSV")
    seed = int(config.train.seed)

    wrapped = {}
    for split_name, base in (("train", subsets["train"]), ("test", subsets["test"])):
        wrapped[split_name] = TriplePocketDataset(
            base,
            neg_lmdb_path=neg_lmdb,
            neg_labels_path=neg_labels,
            neg_weight=neg_weight,
            max_prot_atoms=max_prot_atoms,
            seed=seed + (0 if split_name == "train" else 7919),
            anno_csv=anno_csv,
        )
    if anno_csv:
        # 家族标注表 fail-fast 已在 ctor（缺文件即抛）；这里打印表级摘要供台账核对
        logger.info(f"family anno: {wrapped['train']._anno.summary_line()}")
    else:
        logger.warning("family anno: anno_csv 未提供——family_idx 全 unknown，B1 退化为 v2！")
    logger.info(
        f"Triple datasets: train={len(wrapped['train'])} test={len(wrapped['test'])} "
        f"| neg pool lmdb={neg_lmdb} labels={neg_labels} neg_weight={neg_weight} "
        f"| anno_csv={anno_csv}")
    return wrapped["train"], wrapped["test"]


def _cond_cfg_snapshot(model):
    """ckpt 内 condition_config 快照：携带重建模型条件分支所需的全部参数
    （v2：version/infonce_k/infonce_tau；v3 增 infonce_margin_cap 与 neg_context
    {offset,max_atoms}；v4_b1 增 n_family——generate 侧凭快照重建，无需读训练 yml）。"""
    snap = {
        "mode": model.condition_mode,
        "margin": model.margin,
        "version": model.condition_version,
    }
    if model.condition_version >= 2:
        snap["infonce_k"] = model.infonce_k
        snap["infonce_tau"] = model.infonce_tau
        snap["infonce_margin_cap"] = getattr(model, "infonce_margin_cap", None)
        snap["infonce_z_l2"] = getattr(model, "infonce_z_l2", 0.0)
    if model.condition_version == 3:
        snap["neg_context"] = {"offset": model.neg_offset,
                               "max_atoms": model.neg_max_atoms}
    if model.condition_version == 4:
        snap["n_family"] = model.n_family
    return snap


def save_checkpoint(path, config, it, model, optimizer, scheduler, best_loss, best_iter):
    ckpt = {
        "config": config,  # 完整训练配置（vendor 约定：ckpt['config'] 可直接重建 data/model/condition）
        "condition_config": _cond_cfg_snapshot(model),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "iteration": it,
        "best_loss": best_loss,
        "best_iter": best_iter,
        "torch_rng": torch.get_rng_state(),
        "np_rng": np.random.get_state(),
        "py_rng": random.getstate(),
    }
    if torch.cuda.is_available():
        ckpt["cuda_rng"] = torch.cuda.get_rng_state_all()
    tmp = path + ".tmp"   # 原子写：被 SIGKILL 不留半截 latest.pt（续训链保险）
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def restore_checkpoint(path, model, optimizer, scheduler, device, logger):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    torch.set_rng_state(ckpt["torch_rng"].cpu())
    np.random.set_state(ckpt["np_rng"])
    random.setstate(ckpt["py_rng"])
    if "cuda_rng" in ckpt and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])
        except Exception as e:  # CUDA 设备数变化等场景不阻断续训
            logger.warning(f"cuda rng state 恢复失败（忽略）: {e}")
    logger.info(f"Resumed from {path} (iteration {ckpt['iteration']})")
    return (ckpt["iteration"],
            ckpt.get("best_loss", None), ckpt.get("best_iter", None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--logdir", type=str, default="./logs_contrastive")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--resume", type=str, default="",
                        help="ckpt 路径；或 'auto'（在 --logdir 已有 run 目录中找 latest.pt）。"
                             "B1 微调起点=warm_start_from_vendor.py 产出的 warm ckpt")
    parser.add_argument("--train_report_iter", type=int, default=200)
    parser.add_argument("--max-iters", type=int, default=None,
                        help="覆盖 config.train.max_iters（快速验证截断）")
    parser.add_argument("--val-freq", type=int, default=None,
                        help="覆盖 config.train.val_freq（快速验证窗口内至少一次 validate）")
    parser.add_argument("--max-val-batches", type=int, default=None,
                        help="验证集批次数上限（Day B 2026-10-05 增补，仅监控路径）：G5 split "
                             "test=33390 rows -> full validation (x10 timesteps) takes approx. "
                             "1.5~2h，快速验证/周期监控传小值（如 500）截断；<=0 或缺省 = 全量。"
                             "不影响训练数学；plateau scheduler 依（确定性前缀）子集 loss 步进，"
                             "patience=10 内 lr 不会变动，与全量行为一致")
    args = parser.parse_args()

    config = misc.load_config(args.config)
    config_name = os.path.basename(args.config)
    config_name = config_name[:config_name.rfind(".")]
    misc.seed_all(config.train.seed)

    if args.max_iters is not None:
        config.train.max_iters = int(args.max_iters)
    if args.val_freq is not None:
        config.train.val_freq = int(args.val_freq)

    cond_cfg = config.condition
    lambda_max = float(cond_cfg.get("lambda_neg", 0.1))
    warmup_iters = int(cond_cfg.get("warmup_iters", 5000))
    ckpt_freq = int(config.train.get("ckpt_freq", 2000))

    # ---- Logging / resume 目录语义 ----
    auto_resume = args.resume == "auto"
    if auto_resume:
        log_dir = args.logdir
        assert os.path.isdir(log_dir), f"--resume auto 需要 --logdir 指向已有 run 目录: {log_dir}"
    else:
        log_dir = misc.get_new_log_dir(args.logdir, prefix=config_name, tag=args.tag)
    ckpt_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    vis_dir = os.path.join(log_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)
    logger = misc.get_logger("train_contrastive_v4b1", log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    logger.info(args)
    logger.info(config)
    if not auto_resume:
        shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
        # 源码快照（vendor 快照整个 models/ 目录的等价物：本包自身）
        pkg_dir = Path(fgfr2_model.__file__).parent
        if pkg_dir.resolve() != Path(log_dir).resolve():
            shutil.copytree(pkg_dir, os.path.join(log_dir, "fgfr2_model"),
                            dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))

    # ---- Transforms（vendor 复用） ----
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)
    transform_list = [
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
    ]
    if config.data.transform.random_rot:
        transform_list.append(trans.RandomRotation())
    transform = Compose(transform_list)

    # ---- Datasets（三元组 + 家族标签包装） ----
    logger.info("Loading dataset...")
    train_set, val_set = build_triple_subsets(config, transform, logger)
    logger.info(f"Training: {len(train_set)} Validation: {len(val_set)}")

    collate_exclude_keys = ["ligand_nbh_list"]
    follow_batch = tuple(FOLLOW_BATCH) + tuple(NEG_FOLLOW_BATCH)
    num_workers = int(config.train.num_workers)
    train_iterator = utils_train.inf_iterator(DataLoader(
        train_set,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=num_workers,
        follow_batch=follow_batch,
        exclude_keys=collate_exclude_keys,
        persistent_workers=num_workers > 0,
    ))
    val_loader = DataLoader(
        val_set, config.train.batch_size, shuffle=False,
        follow_batch=follow_batch, exclude_keys=collate_exclude_keys,
        num_workers=min(2, num_workers) if num_workers > 0 else 0,
    )

    # ---- Model ----
    logger.info("Building model...")
    model = ContrastiveScoreModel(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        condition_config=cond_cfg,
    ).to(args.device)
    logger.info(f"condition.mode = {model.condition_mode} (臂 C 开关: naive)")
    if model.condition_version == 4:
        logger.info(f"condition.version = 4 (v4_b1: v2 机制 + 显式家族 emb, "
                    f"n_family={model.n_family}, zeros-init → 起步恒等)")
    else:
        logger.info(f"condition.version = {model.condition_version}"
                    + (f" (neg_context: offset={model.neg_offset} max_atoms={model.neg_max_atoms};"
                       f" margin_cap={model.infonce_margin_cap})"
                       if model.condition_version == 3 else ""))
    logger.info(f"# trainable parameters: {misc.count_parameters(model) / 1e6:.4f} M")
    if model.condition_version == 3 and config.data.transform.get("random_rot", False):
        # v3 坐标系守卫（设计记录 §1.2）：RandomRotation 只旋转主侧字段，负口袋来自
        # 独立 lmdb 不随动——开启即规范偏移坐标系撕裂，直接拒绝训练
        raise ValueError("condition.version=3 要求 data.transform.random_rot=False "
                         "（负上下文规范偏移坐标系假设，见 v3 设计记录 §1.2）")

    # ---- Optimizer / scheduler（vendor 复用） ----
    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    start_it = 0
    best_loss, best_iter = None, None
    resume_path = None
    if auto_resume:
        cand = os.path.join(ckpt_dir, "latest.pt")
        if os.path.exists(cand):
            resume_path = cand
        else:
            logger.warning(f"--resume auto 但未找到 {cand}，从头训练")
    elif args.resume:
        assert os.path.exists(args.resume), args.resume
        resume_path = args.resume
    if resume_path is not None:
        start_it, best_loss, best_iter = restore_checkpoint(
            resume_path, model, optimizer, scheduler, args.device, logger)

    # ---- 训练 step（vendor train() 结构 + neg/family 透传 + λ_neg·L_neg） ----

    def train(it):
        model.train()
        optimizer.zero_grad()
        lam_neg = lambda_neg_schedule(it, lambda_max, warmup_iters)
        for _ in range(config.train.n_acc_batch):
            batch = next(train_iterator).to(args.device)

            protein_noise = torch.randn_like(batch.protein_pos) * config.train.pos_noise_std
            gt_protein_pos = batch.protein_pos + protein_noise
            # 负口袋施加同强度噪声（与主侧上下文正则一致）
            gt_neg_protein_pos = batch.neg_protein_pos + \
                torch.randn_like(batch.neg_protein_pos) * config.train.pos_noise_std

            # v4_b1：family_idx 透传（PyG collate 逐图标量 → (B,) long；兼容 list 形态）
            family_idx = torch.as_tensor(batch.family_idx, dtype=torch.long)
            results = model.get_diffusion_loss(
                protein_pos=gt_protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch.protein_element_batch,

                ligand_pos=batch.ligand_pos,
                ligand_v=batch.ligand_atom_feature_full,
                batch_ligand=batch.ligand_element_batch,

                neg_protein_pos=gt_neg_protein_pos,
                neg_protein_v=batch.neg_protein_atom_feature.float(),
                batch_neg=batch.neg_protein_element_batch,
                family_idx=family_idx,
            )
            loss = results["loss"] + lam_neg * results["loss_neg"]
            loss = loss / config.train.n_acc_batch
            loss.backward()
        orig_grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()

        if it % args.train_report_iter == 0:
            acc = results.get("acc_neg", None)
            acc_str = ("%.3f" % float(acc)) if acc is not None else "n/a"
            logger.info(
                "[Train] Iter %d | Loss %.6f (pos %.6f | v %.6f | neg %.6f x lam %.4f) | "
                "z+ %.4f | z- %.4f | acc_neg %s | Lr: %.6f | Grad Norm: %.6f" % (
                    it, float(loss), float(results["loss_pos"]), float(results["loss_v"]),
                    float(results["loss_neg"]), lam_neg,
                    float(results["z_pos"].mean()), float(results["z_neg"].mean()),
                    acc_str,
                    optimizer.param_groups[0]["lr"], orig_grad_norm,
                )
            )
            for k in ("loss", "loss_pos", "loss_v", "loss_neg", "z_pos", "z_neg"):
                # z_pos/z_neg 为每图 (B,) 向量，标量日志取 batch 均值
                writer.add_scalar(f"train/{k}", float(results[k].mean()), it)
            if acc is not None:
                writer.add_scalar("train/acc_neg", float(acc), it)
            writer.add_scalar("train/lambda_neg", lam_neg, it)
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], it)
            writer.add_scalar("train/grad", orig_grad_norm, it)
            writer.flush()

    # ---- B1 旋钮连通性诊断（同批次真实 vs 置换 family_idx 的前向输出散度） ----
    knob_diag_freq = int(config.train.get("knob_diag_freq", 1000))
    # knob_mode：family（默认，v4_b1 的家族旋钮）| neg（v3 负条件旋钮，对照用）
    knob_mode = str(config.train.get("knob_mode",
                                     "family" if model.condition_version == 4 else "neg"))
    knob_first = [None]  # 首测值（box：闭包内可变）

    def knob_diag(it):
        """三代旁路失效的训练中拦截器（B1 版）。

        family 模式：置换 family_idx 条件本身 → 前向输出散度。散度≈0（且随训练
        不增长）= 家族信号未达去噪主干（旁路）；通路接通 = 散度随训练显著增长。
        家族标签全同批次（degenerate）跳过判读；batch<2 跳过（置换无意义）。
        neg 模式：v3 knob_connectivity_probe 原样（负口袋置换散度）。
        """
        if knob_diag_freq <= 0 or model.condition_mode != "contrastive":
            return
        batch = next(train_iterator).to(args.device)
        if batch.num_graphs < 2:
            logger.info(f"[Knob] Iter {it} | skipped (batch<2, 置换无意义)")
            return
        model.eval()  # 探测用当前权重确定性前向（无 dropout，LayerNorm 无模式差）
        if knob_mode == "family":
            div = family_knob_probe(
                model,
                protein_pos=batch.protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch.protein_element_batch,
                ligand_pos=batch.ligand_pos,
                ligand_v=batch.ligand_atom_feature_full,
                batch_ligand=batch.ligand_element_batch,
                neg_pos=batch.neg_protein_pos,
                neg_v=batch.neg_protein_atom_feature.float(),
                batch_neg=batch.neg_protein_element_batch,
                family_idx=torch.as_tensor(batch.family_idx, dtype=torch.long),
            )
        else:
            div = knob_connectivity_probe(
                model,
                protein_pos=batch.protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch.protein_element_batch,
                ligand_pos=batch.ligand_pos,
                ligand_v=batch.ligand_atom_feature_full,
                batch_ligand=batch.ligand_element_batch,
                neg_pos=batch.neg_protein_pos,
                neg_v=batch.neg_protein_atom_feature.float(),
                batch_neg=batch.neg_protein_element_batch,
            )
        model.train()
        if div.get("degenerate_families", False):
            logger.info(f"[Knob] Iter {it} | skipped (batch 内家族标签全同，置换平凡)")
            return
        if knob_first[0] is None:
            knob_first[0] = div["knob_div"]
        rel = div["knob_div"] / max(knob_first[0], 1e-12)
        logger.info(
            "[Knob] Iter %d | mode=%s | knob_div %.6f A | first %.6f | ratio_vs_first %.2fx | "
            "div_max %.6f | (bypass failure = divergence stalls near 0; criterion = end >5x first value and >0.1 A)"
            % (it, knob_mode, div["knob_div"], knob_first[0], rel, div["knob_div_max"]))
        writer.add_scalar("train/knob_div", div["knob_div"], it)
        writer.add_scalar("train/knob_div_ratio_vs_first", rel, it)
        writer.flush()

    def validate(it):
        sum_loss, sum_loss_pos, sum_loss_v, sum_loss_neg = 0, 0, 0, 0
        sum_zp, sum_zn, sum_acc, sum_n = 0, 0, 0, 0
        with torch.no_grad():
            model.eval()
            n_val_cap = args.max_val_batches if (
                args.max_val_batches is not None and args.max_val_batches > 0) else None
            for bi, batch in enumerate(val_loader):
                if n_val_cap is not None and bi >= n_val_cap:
                    break
                batch = batch.to(args.device)
                batch_size = batch.num_graphs
                neg_kwargs = {}
                if model.condition_mode == "contrastive":
                    neg_kwargs = dict(
                        neg_protein_pos=batch.neg_protein_pos,
                        neg_protein_v=batch.neg_protein_atom_feature.float(),
                        batch_neg=batch.neg_protein_element_batch,
                    )
                # v4_b1：验证侧同样透传真实 family_idx（与训练同口径）
                fam_kwargs = {}
                if model.condition_version == 4:
                    fam_kwargs = dict(family_idx=torch.as_tensor(
                        batch.family_idx, dtype=torch.long))
                for t in np.linspace(0, model.num_timesteps - 1, 10).astype(int):
                    time_step = torch.tensor([t] * batch_size).to(args.device)
                    results = model.get_diffusion_loss(
                        protein_pos=batch.protein_pos,
                        protein_v=batch.protein_atom_feature.float(),
                        batch_protein=batch.protein_element_batch,

                        ligand_pos=batch.ligand_pos,
                        ligand_v=batch.ligand_atom_feature_full,
                        batch_ligand=batch.ligand_element_batch,
                        time_step=time_step,
                        **neg_kwargs,
                        **fam_kwargs,
                    )
                    sum_loss += float(results["loss"]) * batch_size
                    sum_loss_pos += float(results["loss_pos"]) * batch_size
                    sum_loss_v += float(results["loss_v"]) * batch_size
                    sum_loss_neg += float(results["loss_neg"]) * batch_size
                    sum_zp += float(results["z_pos"].mean()) * batch_size
                    sum_zn += float(results["z_neg"].mean()) * batch_size
                    acc = results.get("acc_neg", None)
                    if acc is not None:
                        sum_acc += float(acc) * batch_size
                    sum_n += batch_size

        avg_loss = sum_loss / sum_n
        avg_loss_neg = sum_loss_neg / sum_n

        if config.train.scheduler.type == "plateau":
            scheduler.step(avg_loss)
        elif config.train.scheduler.type == "warmup_plateau":
            scheduler.step_ReduceLROnPlateau(avg_loss)
        else:
            scheduler.step()

        logger.info(
            "[Validate] Iter %05d | Loss %.6f | Loss pos %.6f | Loss v %.6f e-3 | "
            "L_neg %.6f | z+ %.4f | z- %.4f | acc_neg %.3f" % (
                it, avg_loss, sum_loss_pos / sum_n, sum_loss_v / sum_n * 1000,
                avg_loss_neg, sum_zp / sum_n, sum_zn / sum_n,
                sum_acc / sum_n if sum_acc > 0 else 0.0,
            )
        )
        if model.condition_version == 4:
            # v4_b1：家族标签 join 覆盖率周期监控（n_miss_* 抬升 = anno 覆盖缺口）
            logger.info(f"[Validate] family_stats(train): {train_set.family_stats()}")
        if n_val_cap is not None:
            logger.info(f"[Validate] (capped at {n_val_cap} batches, n_samples={sum_n})")
        for k, v in (("val/loss", avg_loss), ("val/loss_pos", sum_loss_pos / sum_n),
                     ("val/loss_v", sum_loss_v / sum_n), ("val/loss_neg", avg_loss_neg),
                     ("val/z_pos", sum_zp / sum_n), ("val/z_neg", sum_zn / sum_n),
                     ("val/acc_neg", sum_acc / sum_n if sum_acc > 0 else 0.0)):
            writer.add_scalar(k, v, it)
        writer.flush()
        return avg_loss

    # ---- 主循环（vendor 结构 + 周期 latest.pt + 安全退出 + OOM 一次降半） ----
    oom_halved = [False]

    def _rebuild_train_iterator():
        """OOM 降半后按新 batch_size 重建训练 iterator（val_loader 不重建——逐批评估）。"""
        return utils_train.inf_iterator(DataLoader(
            train_set,
            batch_size=config.train.batch_size,
            shuffle=True,
            num_workers=num_workers,
            follow_batch=follow_batch,
            exclude_keys=collate_exclude_keys,
            persistent_workers=num_workers > 0,
        ))

    try:
        for it in range(start_it + 1, config.train.max_iters + 1):
            try:
                train(it)
            except torch.cuda.OutOfMemoryError:
                # 显存兜底：一次 OOM 自动 batch 减半（仅一次，再 OOM 即真失败）。
                # 减半后 K=min(infonce_k,B-1) 相应下降（B1 起步 batch 2 → K=1，再降 B=1
                # 时 InfoNCE 自动跳过 K=0 分支）。
                if oom_halved[0] or config.train.batch_size <= 1:
                    raise
                oom_halved[0] = True
                old_bs = int(config.train.batch_size)
                config.train.batch_size = max(1, old_bs // 2)
                logger.warning(
                    f"[OOM] CUDA OOM @iter {it}：batch_size {old_bs}->{config.train.batch_size}"
                    f"（一次性降半；K=min(3,B-1)={min(3, config.train.batch_size - 1)}），"
                    f"重建 iterator 后重试本 iter")
                torch.cuda.empty_cache()
                optimizer.zero_grad()
                train_iterator = _rebuild_train_iterator()
                train(it)
            if it % knob_diag_freq == 0:
                knob_diag(it)
            if it % ckpt_freq == 0:
                save_checkpoint(os.path.join(ckpt_dir, "latest.pt"), config, it, model,
                                optimizer, scheduler, best_loss, best_iter)
            if it % config.train.val_freq == 0 or it == config.train.max_iters:
                val_loss = validate(it)
                if best_loss is None or val_loss < best_loss:
                    logger.info(f"[Validate] Best val loss achieved: {val_loss:.6f}")
                    best_loss, best_iter = val_loss, it
                    torch.save({
                        "config": config,
                        "condition_config": _cond_cfg_snapshot(model),
                        "model": model.state_dict(),
                        "iteration": it,
                    }, os.path.join(ckpt_dir, "%d.pt" % it))
                else:
                    logger.info(f"[Validate] Val loss is not improved. "
                                f"Best val loss: {best_loss:.6f} at iter {best_iter}")
                save_checkpoint(os.path.join(ckpt_dir, "latest.pt"), config, it, model,
                                optimizer, scheduler, best_loss, best_iter)
    except KeyboardInterrupt:
        logger.info("Terminating (KeyboardInterrupt) — saving latest checkpoint...")
        save_checkpoint(os.path.join(ckpt_dir, "latest.pt"), config, it, model,
                        optimizer, scheduler, best_loss, best_iter)
        logger.info(f"Saved {os.path.join(ckpt_dir, 'latest.pt')} at iter {it}. "
                    f"续训: --resume auto --logdir {log_dir}")
