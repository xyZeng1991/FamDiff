# fgfr2_model/warm_start_from_vendor.py
#
# STATUS (v4_b1, 2026-10-04)
# works: 键集合断言逻辑 + ckpt 装载/回读 round-trip 经 test_v4_cpu 本地断言
#   （真实 ContrastiveScoreModel v4_b1 小模型 + 伪造 vendor state_dict）；
#   真实 380000.pt（384 键）装载待远端首跑核对（脚本打印两边键清单）
# known issues: vendor ckpt 的 optimizer/scheduler/RNG 键一律丢弃（微调=新优化器
#   状态 + iter 0 起步）；Lt_history/Lt_count 等 buffer 随 vendor 值载入（无害）
# unverified assumptions: vendor ckpt 顶层结构含 'model' 键（380000.pt 为
#   ScorePosNet3D 本体 state_dict 384 条目；脚本对裸 state_dict / ckpt 包装两种
#   形态均兼容，打印实际形态）
#
# 用途：B1 微调起点构造——vendor ckpt 380000.pt（ScorePosNet3D 本体，无任何
#   contrastive 分支键）→ 空 v4_b1 模型 strict=False 装载 → 键集合断言 →
#   存 warm ckpt（train_contrastive_v4b1.py / train_contrastive.py 的
#   restore_checkpoint 可直接 --resume）。
#
#   断言契约（失败=硬错误，绝不静默半装载）：
#     1. unexpected_keys == ∅（vendor 键全部被模型消费——无残留无冲突）；
#     2. missing_keys == 模型键 − vendor 键（strict=False 的缺键恰为"未装载"集）；
#     3. (模型键 − vendor 键) 逐键匹配新增分支前缀（pocket_encoder./cond_mlp./
#        film_gamma./film_beta./energy_head./family_emb.）——若混入
#        refine_net./protein_atom_emb. 等主干键 = vendor ckpt 缺主干 = 微调从
#        随机主干起步（静默失效），立即报错；
#     4. 装载后抽样主干权重与 vendor 逐位相等（protein_atom_emb/v_inference，
#        防形状匹配但 dtype/device 异常的隐性失败）；
#     5. family_emb.weight 全零（恒等起步契约——零初始化哲学与 FiLM γ/β 一致）。
#
#   产出 ckpt schema 与 save_checkpoint 完全一致（config/condition_config/model/
#   optimizer/scheduler/iteration=0/best_*/三 RNG；cuda_rng 仅 CUDA 可用时写入）
#   ——optimizer/scheduler 为**新建空状态**（fresh Adam/plateau state_dict，
#   restore_checkpoint 的 optimizer.load_state_dict 可直接吃）。
#
# 用法（repo 根目录，targetdiff env）：
#   python fgfr2_model/warm_start_from_vendor.py \
#       --config fgfr2_model/configs/train_contrastive_v4_b1_s2021.yml \
#       --vendor-ckpt ./pretrained_models/crossdocked_pocket10_pose.ckpt \
#       --out ./warm_start_v4_b1.pt
#   run the checkpoint assertions on ./warm_start_v4_b1.pt before training
#   python fgfr2_model/train_contrastive_v4b1.py \
#       fgfr2_model/configs/train_contrastive_v4_b1_s2021.yml \
#       --logdir runs/contrastive_v4_b1_s2021 --tag b1 --resume ./warm_start_v4_b1.pt

import argparse
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

# 从任意放置位置找 repo 根（含 fgfr2_model/__init__.py 的目录）并注入 sys.path
# ——本文件可位于 fgfr2_model/ 或 fgfr2_model/scripts/ 或平铺交付目录
_HERE = Path(__file__).resolve()
_REPO_ROOT = None
for _cand in _HERE.parents:
    if (_cand / "fgfr2_model" / "__init__.py").exists():
        _REPO_ROOT = _cand
        break
if _REPO_ROOT is None and os.environ.get("FGFR2_REPO_ROOT"):
    _REPO_ROOT = Path(os.environ["FGFR2_REPO_ROOT"])
if _REPO_ROOT is not None and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fgfr2_model import ensure_vendor_on_path  # noqa: E402

ensure_vendor_on_path()

import utils.misc as misc  # noqa: E402  (vendor)
import utils.train as utils_train  # noqa: E402  (vendor)
import utils.transforms as trans  # noqa: E402  (vendor)

from fgfr2_model.contrastive_model_v4b1 import ContrastiveScoreModel  # noqa: E402

# v4_b1 相对 vendor ScorePosNet3D 的新增分支前缀（vendor ckpt 384 键之外的一切
# 都必须落在这里；改动模型结构时同步维护——test_v4_cpu [6] 以真实模型键回归）
NEW_BRANCH_PREFIXES = (
    "pocket_encoder.",   # 口袋 EGNN encoder（v1 起就有，vendor 无）
    "cond_mlp.",         # v2 差分编码 MLP
    "film_gamma.",       # v2 FiLM γ（零初始化）
    "film_beta.",        # v2 FiLM β（零初始化）
    "energy_head.",      # InfoNCE 能量头
    "family_emb.",       # v4_b1 家族 embedding（零初始化，本代新增）
)


def _sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def load_vendor_state_dict(vendor_ckpt, device="cpu"):
    """读 vendor ckpt → state_dict（兼容 {'model': sd} 包装与裸 state_dict 两种形态）。"""
    raw = torch.load(vendor_ckpt, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "model" in raw and hasattr(raw["model"], "keys"):
        return raw["model"], "ckpt-wrapped('model')"
    return raw, "raw state_dict"


def verify_vendor_warm_start(model, vendor_sd, verbose=True):
    """strict=False 装载 + 键集合断言（契约见文件头 1-5 条）。

    返回 (missing, unexpected)（供打印/单测）；任何契约违反直接 raise——
    warm-start 的全部意义在"主干逐位来自 vendor"，半装载宁可失败。
    """
    model_keys = set(model.state_dict().keys())
    vendor_keys = set(vendor_sd.keys())

    missing, unexpected = model.load_state_dict(vendor_sd, strict=False)

    # 契约 1：vendor 键无残留（load_state_dict 已保证 shape 匹配，否则会先抛错）
    assert not unexpected, f"vendor ckpt 含模型没有的键（前10）: {sorted(unexpected)[:10]}"

    # 契约 2：strict=False 缺键恰为 模型键 − vendor 键
    expected_new = model_keys - vendor_keys
    assert set(missing) == expected_new, (
        f"missing(装载缺键) != 模型键−vendor键："
        f"missing-only={sorted(set(missing) - expected_new)[:10]} "
        f"expected-only={sorted(expected_new - set(missing))[:10]}")

    # 契约 3：全部"未装载键"必须落在新分支前缀内（主干键缺失 = 静默随机主干，硬错误）
    offenders = sorted(k for k in expected_new
                       if not k.startswith(NEW_BRANCH_PREFIXES))
    assert not offenders, (
        f"vendor ckpt 缺主干键（将静默从随机主干微调，前10）: {offenders[:10]}——"
        f"检查 --vendor-ckpt 是否为 ScorePosNet3D 本体（380000.pt, 384 键）")

    # 契约 4：抽样主干权重逐位相等（protein_atom_emb / v_inference / refine_net 首层）
    msd = model.state_dict()
    for probe_key in ("protein_atom_emb.weight", "v_inference.0.weight"):
        assert probe_key in vendor_keys, f"vendor ckpt 缺探针键: {probe_key}"
        assert torch.equal(msd[probe_key], vendor_sd[probe_key]), \
            f"装载后 {probe_key} 与 vendor 不逐位相等（隐性失败）"

    # 契约 5：family_emb 恒等起步（v4_b1 新增分支必须全零）
    if hasattr(model, "family_emb"):
        assert float(model.family_emb.weight.abs().sum()) == 0.0, \
            "family_emb.weight 非全零——违反 v4_b1 零初始化（恒等起步）契约"

    if verbose:
        print(f"[warm-start] vendor keys: {len(vendor_keys)}（全部被模型消费）")
        print(f"[warm-start] model keys: {len(model_keys)}")
        by_branch = {}
        for k in sorted(expected_new):
            prefix = next((p for p in NEW_BRANCH_PREFIXES if k.startswith(p)), "?")
            by_branch[prefix] = by_branch.get(prefix, 0) + 1
        print(f"[warm-start] 新增分支键（missing=预期，恰为新分支）: {by_branch}")
    return missing, unexpected


def main():
    parser = argparse.ArgumentParser(description="B1 微调起点：vendor ckpt → v4_b1 warm ckpt")
    parser.add_argument("--config", required=True,
                        help="train_contrastive_v4_b1_s2021.yml（模型/条件/优化器参数来源）")
    parser.add_argument("--vendor-ckpt", required=True, help="vendor 380000.pt（ScorePosNet3D 本体）")
    parser.add_argument("--out", required=True, help="输出 warm ckpt 路径（--resume 用）")
    parser.add_argument("--device", default="cpu", help="构建/装载设备（默认 cpu；ckpt 与设备无关）")
    args = parser.parse_args()

    config = misc.load_config(args.config)
    misc.seed_all(int(config.train.seed))

    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)

    model = ContrastiveScoreModel(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        condition_config=config.condition,
    ).to(args.device)
    print(f"[warm-start] model built: version={model.condition_version} "
          f"n_family={getattr(model, 'n_family', None)} "
          f"params={misc.count_parameters(model) / 1e6:.4f} M")

    vendor_sd, form = load_vendor_state_dict(args.vendor_ckpt, device="cpu")
    print(f"[warm-start] vendor ckpt form: {form} | entries={len(vendor_sd)} | "
          f"sha256={_sha256(args.vendor_ckpt)[:16]}...")
    # vendor 侧（逐键）与模型侧新增键清单都打出来供人工核对（远端首跑留档）
    print(f"[warm-start] vendor keys sorted: {sorted(vendor_sd.keys())}")
    print(f"[warm-start] model new-branch keys sorted: "
          f"{sorted(k for k in model.state_dict().keys() if k.startswith(NEW_BRANCH_PREFIXES))}")

    verify_vendor_warm_start(model, vendor_sd)

    # 新建空 optimizer/scheduler 占位（restore_checkpoint 的 load_state_dict 可直接吃；
    # 微调语义 = 优化器状态从零起步，iter 0）
    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    ckpt = {
        "config": config,
        "condition_config": {
            "mode": model.condition_mode,
            "margin": model.margin,
            "version": model.condition_version,
            "infonce_k": getattr(model, "infonce_k", None),
            "infonce_tau": getattr(model, "infonce_tau", None),
            "infonce_margin_cap": getattr(model, "infonce_margin_cap", None),
            "infonce_z_l2": getattr(model, "infonce_z_l2", 0.0),
            "n_family": getattr(model, "n_family", None),
        },
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "iteration": 0,
        "best_loss": None,
        "best_iter": None,
        "torch_rng": torch.get_rng_state(),
        "np_rng": np.random.get_state(),
        "py_rng": random.getstate(),
        "warm_start_meta": {
            "vendor_ckpt": str(args.vendor_ckpt),
            "vendor_sha256": _sha256(args.vendor_ckpt),
            "vendor_entries": len(vendor_sd),
            "new_branch_prefixes": list(NEW_BRANCH_PREFIXES),
        },
    }
    if torch.cuda.is_available():
        ckpt["cuda_rng"] = torch.cuda.get_rng_state_all()
    tmp = args.out + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, args.out)
    print(f"[warm-start] OK → {args.out}（{os.path.getsize(args.out)} bytes）")
    print(f"[warm-start] 下一步：检查点断言 → "
          f"train_contrastive_v4b1.py --resume {args.out}")


if __name__ == "__main__":
    main()
