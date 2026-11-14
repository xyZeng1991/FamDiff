# sanity_permutation_test_b1.py --- paired sign-flip permutation audit of the
# explicit family-label conditioning (FamDiff-label).
#
# Criterion (fixed before the experiment): for each test pocket, generate 50
# molecules twice under the same pinned positive context (the FGFR2 pocket) ---
# normal (true family_idx) vs permuted (deranged family_idx) --- with negative-
# pocket anchors and all other sampling inputs identical, so the family label
# is the single varied factor. Both arms are docked into the four-receptor FGFR
# panel; Sel_norm is computed per molecule from per-pocket Z-normalized docking
# scores; the paired difference is tested by a sign-flip permutation test
# (n_perm = 10,000). p < 0.05 => PASS, else FAIL.
#
# Two-step usage (docking pipeline in between):
#   python sanity_permutation_test_b1.py generate --ckpt <ckpt> --out <dir> \
#       --neg_lmdb <lmdb> --neg_labels <labels.json>
#   #  ... dock both SDF arms with the four-receptor panel ...
#   python sanity_permutation_test_b1.py evaluate --normal normal.csv \
#       --permuted permuted.csv --calib <calib.json> --out report.json
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

# 脚本直接运行时保证 fgfr2_model 包可导入（脚本位于 fgfr2_model/ 下）
_SYS_ROOT = str(Path(__file__).resolve().parents[1])
if _SYS_ROOT not in sys.path:
    sys.path.insert(0, _SYS_ROOT)

from fgfr2_model import ensure_vendor_on_path  # noqa: E402

ensure_vendor_on_path()

from fgfr2_model.contrastive_model_v4b1 import (  # noqa: E402  (B1 家族口径单一真源)
    UNKNOWN_FAMILY_IDX,
    family_idx_to_name,
)

FAMILIES = ("FGFR1", "FGFR3", "FGFR4")  # 负锚点家族（P2 §3.3；两组同锚，仅 family_idx 置换）
TARGET = "FGFR2"
DEFAULT_CALIB = os.path.expanduser("calib/16_calib_result.json")
DEFAULT_ANNO = "./data/anno_master.csv"
DEFAULT_ANNO_FALLBACK = os.path.expanduser("anno/anno_master.csv")


# ======================================================================
# generate 子命令
# ======================================================================

def _build_anchor_pool(neg_lmdb, neg_labels, max_prot_atoms=None):
    """负锚点池：{family: 蛋白侧张量字典}（每个家族取池内首个条目作锚点）。

    推理期负锚点语义（P2 §3.3）：e- = FGFR1/3/4 holo 嵌入
    （5EW8/4V04/3RHX；4K33；4QQT/6V9C）——锚点条目由 P2 数据任务写入负库，
    此处按家族标签取池内首个；库内条目顺序由生产脚本保证锚点优先。
    """
    try:
        from fgfr2_model.triple_dataset_v4b1 import load_neg_pool
    except ImportError:
        from fgfr2_model.triple_dataset import load_neg_pool

    pool = load_neg_pool(neg_lmdb, max_prot_atoms)
    labels = {}
    if os.path.exists(neg_labels):
        with open(neg_labels, "r") as f:
            labels = {int(k): str(v) for k, v in json.load(f).items()}
    fam_key = {"F1": "FGFR1", "F3": "FGFR3", "F4": "FGFR4",
               "FGFR1": "FGFR1", "FGFR3": "FGFR3", "FGFR4": "FGFR4"}
    anchors = {}
    for entry in pool:
        lab = labels.get(entry["idx"], "")
        fam = fam_key.get(lab)
        if fam is not None and fam not in anchors:
            anchors[fam] = entry
    missing = [f for f in FAMILIES if f not in anchors]
    if missing:
        raise RuntimeError(f"负锚点池缺少家族 {missing}（检查 {neg_lmdb} 与 {neg_labels}）")
    return anchors


def _derangement(values, rng):
    """values 的随机错排（无不动点）；失败退化为 roll(1)（仍保证错配）。"""
    n = len(values)
    idx = np.arange(n)
    for _ in range(1000):
        perm = rng.permutation(n)
        if all(values[perm[i]] != values[i] for i in range(n)):
            return values[perm]
    return np.roll(values, 1)


def _family_permutation(normal_idx, rng):
    """B1 置换条件：normal family_idx 数组的非平凡置换（无不动点）。

    全同数组（derangement 不存在，_derangement 的 roll 兜底=原数组）→ 直接
    RuntimeError：置换平凡则 normal/permuted 两组条件相同，检验无意义——
    宁可换 pocket_ids 也不出假数据。
    """
    permuted = _derangement(normal_idx, rng)
    if np.array_equal(permuted, normal_idx):
        raise RuntimeError(
            f"family_idx 置换平凡（数组全同或兜底退化）: {list(normal_idx)}——"
            f"请扩大/更换 --pocket_ids 使家族标签有多样性")
    return permuted


def _load_pocket_families(test_set, pocket_ids, anno_csv):
    """按 anno_master 给每个测试口袋打家族 idx（protein_filename join；缺→unknown 计数）。"""
    from fgfr2_model.triple_dataset_v4b1 import FamilyAnnotationTable

    table = FamilyAnnotationTable(anno_csv)
    fam_idx, names, n_unknown = [], [], 0
    for pid in pocket_ids:
        data = test_set[pid]
        f = table.lookup(getattr(data, "protein_filename", None))
        fam_idx.append(f)
        names.append(family_idx_to_name(f))
        if f == UNKNOWN_FAMILY_IDX:
            n_unknown += 1
    arr = np.asarray(fam_idx, dtype=np.int64)
    print(f"[sanity] pocket family join: {table.summary_line()}")
    print(f"[sanity] test pockets family_idx: {arr.tolist()} ({[family_idx_to_name(i) for i in arr]})")
    if n_unknown > len(pocket_ids) // 2:
        print(f"[sanity] WARNING: unknown 占比 {n_unknown}/{len(pocket_ids)} > 1/2——"
              f"家族条件大部分缺省，检验功效存疑（核对 anno 路径与 test 口袋覆盖）")
    return arr


def _sample_pocket(model, data, num_mols, batch_size, device, neg_entry,
                   num_steps=None, sample_num_atoms="prior", family_idx=None):
    """单口袋批量采样（结构复刻 vendor scripts/sample_diffusion.py:31 的循环体，
    增加 neg/family 透传）。返回 pos_list / v_list（numpy）。"""
    import torch
    from torch_geometric.data import Batch
    from torch_scatter import scatter_mean
    from datasets.pl_data import FOLLOW_BATCH
    from models.molopt_score_model import log_sample_categorical
    from utils.evaluation import atom_num

    all_pos, all_v = [], []
    num_batch = int(np.ceil(num_mols / batch_size))
    for i in range(num_batch):
        n_data = batch_size if i < num_batch - 1 else num_mols - batch_size * (num_batch - 1)
        batch = Batch.from_data_list([data.clone() for _ in range(n_data)],
                                     follow_batch=FOLLOW_BATCH).to(device)
        # B1：同一口袋复制 n_data 份 → family_idx 也复制 n_data 份（batch 内同家族）
        fam_t = None
        if family_idx is not None:
            fam_t = torch.full((n_data,), int(family_idx), dtype=torch.long, device=device)
        with torch.no_grad():
            batch_protein = batch.protein_element_batch
            if sample_num_atoms == "prior":
                pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy())
                ligand_num_atoms = [int(atom_num.sample_atom_num(pocket_size)) for _ in range(n_data)]
                batch_ligand = torch.repeat_interleave(
                    torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == "ref":
                batch_ligand = batch.ligand_element_batch
            else:
                raise ValueError(sample_num_atoms)

            center_pos = scatter_mean(batch.protein_pos, batch_protein, dim=0)
            batch_center_pos = center_pos[batch_ligand]
            init_ligand_pos = batch_center_pos + torch.randn_like(batch_center_pos)
            uniform_logits = torch.zeros(len(batch_ligand), model.num_classes).to(device)
            init_ligand_v = log_sample_categorical(uniform_logits)

            # 负条件：同一锚点口袋复制 n_data 份（与正口袋同 batch 语义）
            neg_n = neg_entry["n"]
            neg_protein_pos = neg_entry["pos"].to(device).repeat(n_data, 1)
            neg_protein_v = neg_entry["feat"].to(device).float().repeat(n_data, 1)
            batch_neg = torch.repeat_interleave(
                torch.arange(n_data), torch.full((n_data,), neg_n)).to(device)

            r = model.sample_diffusion(
                protein_pos=batch.protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch_protein,
                init_ligand_pos=init_ligand_pos,
                init_ligand_v=init_ligand_v,
                batch_ligand=batch_ligand,
                num_steps=num_steps,
                center_pos_mode="protein",
                neg_protein_pos=neg_protein_pos,
                neg_protein_v=neg_protein_v,
                batch_neg=batch_neg,
                family_idx=fam_t,           # B1：normal=真实家族 / permuted=置换家族
            )
            ligand_cum = np.cumsum([0] + ligand_num_atoms)
            pos = r["pos"].cpu().numpy()
            v = r["v"].cpu().numpy()
            all_pos += [pos[ligand_cum[k]:ligand_cum[k + 1]] for k in range(n_data)]
            all_v += [v[ligand_cum[k]:ligand_cum[k + 1]] for k in range(n_data)]
    return all_pos, all_v


def cmd_generate(args):
    import torch
    from torch_geometric.transforms import Compose
    import utils.misc as misc
    import utils.transforms as trans
    from datasets import get_dataset
    from fgfr2_model.contrastive_model_v4b1 import ContrastiveScoreModel
    from fgfr2_model.triple_dataset_v4b1 import _featurize_neg_protein

    misc.seed_all(args.seed)
    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    config = ckpt["config"]

    condition_config = ckpt.get("condition_config", None) or config.get("condition", None)
    mode = str((condition_config or {}).get("mode", "contrastive"))
    version = int((condition_config or {}).get("version", 1))
    assert mode == "contrastive", (
        f"ckpt condition.mode={mode}——naive（臂 C）模型无负条件依赖，sanity check 不适用")
    assert version == 4, (
        f"B1 sanity 需要 condition.version=4 ckpt（实得 {version}）——"
        f"v1/v2/v3 的 sanity 用原 sanity_permutation_test.py")

    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = config.data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    transform = Compose([protein_featurizer, ligand_featurizer, trans.FeaturizeLigandBond()])

    _, subsets = get_dataset(config=config.data, transform=transform)
    test_set = subsets["test"]

    model = ContrastiveScoreModel(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        condition_config=condition_config,
    ).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    neg_lmdb = args.neg_lmdb or os.environ.get("NEG_LMDB_PATH")
    assert neg_lmdb, "需要 --neg_lmdb 或 env NEG_LMDB_PATH"
    neg_labels = args.neg_labels
    anchors = _build_anchor_pool(neg_lmdb, neg_labels)
    for fam, entry in anchors.items():
        entry["feat"] = _featurize_neg_protein(
            entry["element"], entry["atom_to_aa_type"], entry["is_backbone"])

    if args.pocket_ids:
        pocket_ids = [int(x) for x in args.pocket_ids.split(",")]
    else:
        pocket_ids = list(range(args.num_pockets))
    n = len(pocket_ids)

    # anno 解析顺序：--anno > env FGFR2_ANNO_CSV > ./data/anno_master.csv >
    anno_csv = args.anno or os.environ.get("FGFR2_ANNO_CSV")
    if not anno_csv:
        anno_csv = DEFAULT_ANNO if os.path.exists(DEFAULT_ANNO) else DEFAULT_ANNO_FALLBACK
    normal_fam = _load_pocket_families(test_set, pocket_ids, anno_csv)   # 真实家族（B1 条件）
    rng = np.random.default_rng(args.seed)
    permuted_fam = _family_permutation(normal_fam, rng)   # 同一口袋置换家族标签（P2 §3.5 B1 版）
    # 负锚点两组同锚（FAMILIES[k%3]）：B1 单变量=家族标签本身，负条件不随之变化
    anchor_fam = np.array([FAMILIES[k % 3] for k in range(n)])
    print(f"[sanity] normal family_idx:   {normal_fam.tolist()} "
          f"({[family_idx_to_name(i) for i in normal_fam]})")
    print(f"[sanity] permuted family_idx: {permuted_fam.tolist()} "
          f"({[family_idx_to_name(i) for i in permuted_fam]})")
    print(f"[sanity] neg anchor families（两组一致）: {list(anchor_fam)}")

    # SDF 写出（rdkit/openbabel 延迟导入——dock 环境亦可用本脚本）
    from rdkit import Chem
    from rdkit.Chem import SDWriter
    from utils.reconstruct import reconstruct_from_generated, MolReconsError

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    manifest = []
    for cond_name, fam_arr in (("normal", normal_fam), ("permuted", permuted_fam)):
        if cond_name not in conds:
            continue
        for k, pid in enumerate(pocket_ids):
            data = test_set[pid]
            entry = anchors[anchor_fam[k]]           # 两组同锚：负条件严格相同
            ligand_id_prefix = f"p{pid:03d}"
            out_dir = Path(args.out) / cond_name / f"pocket_{pid:03d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            sdf_path = out_dir / "mols.sdf"
            if sdf_path.exists():
                with open(sdf_path, "rb") as f:
                    n_have = sum(1 for _ in Chem.ForwardSDMolSupplier(f, sanitize=False))
                if n_have >= args.num_mols:
                    manifest.append({
                        "pocket_id": pid, "condition": cond_name,
                        "family_idx": int(fam_arr[k]),
                        "family_label": family_idx_to_name(fam_arr[k]),
                        "neg_family": str(anchor_fam[k]),
                        "neg_pool_idx": int(entry["idx"]),
                        "ligand_prefix": ligand_id_prefix,
                        "n_generated": n_have, "n_reconstructed": n_have,
                        "n_recon_fail": 0, "sdf": str(sdf_path), "skipped_existing": True,
                    })
                    print(f"[sanity] skip existing {cond_name} pocket {pid} ({n_have} mols)")
                    continue
            all_pos, all_v = _sample_pocket(
                model, data, args.num_mols, args.batch_size, args.device, entry,
                num_steps=args.num_steps, family_idx=int(fam_arr[k]))
            mol_files, n_recon_fail = [], 0
            writer = SDWriter(str(out_dir / "mols.sdf"))
            for m, (pos, v) in enumerate(zip(all_pos, all_v)):
                ligand_id = f"{ligand_id_prefix}_m{m:03d}"
                try:
                    atomic_nums = trans.get_atomic_number_from_index(v, ligand_atom_mode)
                    aromatic = trans.is_aromatic_from_index(v, ligand_atom_mode) \
                        if ligand_atom_mode in ("add_aromatic", "full") else None
                    mol = reconstruct_from_generated(pos.astype(np.float64),
                                                     atomic_nums, aromatic=aromatic)
                    if mol is None:
                        raise MolReconsError("None mol")
                    mol.SetProp("_Name", ligand_id)
                    writer.write(mol)
                    mol_files.append(ligand_id)
                except Exception as e:
                    n_recon_fail += 1
                    print(f"[sanity] reconstruct failed {ligand_id}: {e}")
            writer.close()
            manifest.append({
                "pocket_id": pid, "condition": cond_name,
                "family_idx": int(fam_arr[k]),
                "family_label": family_idx_to_name(fam_arr[k]),
                "neg_family": str(anchor_fam[k]),
                "neg_pool_idx": int(entry["idx"]),
                "ligand_prefix": ligand_id_prefix,
                "n_generated": len(all_pos), "n_reconstructed": len(mol_files),
                "n_recon_fail": n_recon_fail, "sdf": str(out_dir / "mols.sdf"),
            })
            print(f"[sanity] {cond_name} pocket {pid}: {len(mol_files)}/{len(all_pos)} mols "
                  f"(family={family_idx_to_name(fam_arr[k])}, neg={anchor_fam[k]})")

    manifest_name = "manifest.json" if len(conds) == 2 else "manifest_" + "_".join(conds) + ".json"
    out_path = Path(args.out) / manifest_name
    if out_path.exists():
        try:
            old = json.load(open(out_path))
            seen = {e["pocket_id"] for e in manifest}
            for e in old.get("entries", []):
                if e.get("condition") in conds and e["pocket_id"] not in seen:
                    manifest.append(e)
            manifest.sort(key=lambda e: (e.get("condition", ""), e["pocket_id"]))
        except (ValueError, KeyError):
            pass
    with open(out_path, "w") as f:
        json.dump({"ckpt": args.ckpt, "num_pockets": n, "num_mols": args.num_mols,
                   "seed": args.seed, "conditions": conds, "permutation": "family_idx",
                   "entries": manifest}, f, indent=1)
    print(f"[sanity] generate 完成 → {out_path}（entries={len(manifest)}，含合并）；下一步：两组 SDF 各自过"
          f" FGFR 四口袋 dock 管线 → evaluate")


# ======================================================================
# evaluate 子命令（与 sanity_permutation_test.py 逐行一致——判定链路不变）
# ======================================================================

def _load_panel_csv(path, score_col="score"):
    """读取 dock CSV → {ligand_id: {family: score}}（列: ligand,receptor,dock_e,score,minimize）。"""
    rows = {}
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            lig = row["ligand"]
            rec = row["receptor"].strip().upper()
            fam = _normalize_family(rec)
            if fam is None:
                continue
            rows.setdefault(lig, {})[fam] = float(row[score_col])
    return rows


def _normalize_family(rec):
    """receptor 标识 → FGFR 家族名（兼容 PDB id / FGFR1 / F1 三种写法）。"""
    try:
        from eval.selectivity_panel import FGFR_HOLO_STRUCTURES
        pdb2fam = {pdb: fam for fam, pdbs in FGFR_HOLO_STRUCTURES.items() for pdb in pdbs}
    except Exception:
        pdb2fam = {"5EW8": "FGFR1", "4V04": "FGFR1", "3RHX": "FGFR1",
                   "4K33": "FGFR3", "4QQT": "FGFR4", "6V9C": "FGFR4"}
    if rec in pdb2fam:
        return pdb2fam[rec]
    if rec.startswith("FGFR"):
        return rec if rec[4].isdigit() else None
    short = {"F1": "FGFR1", "F2": "FGFR2", "F3": "FGFR3", "F4": "FGFR4"}
    return short.get(rec)


def _sel_norm_panel(scores, params):
    """Sel_norm 面板（四口袋 z 差分）：{X: z_FGFR2 − z_X, X ∈ FGFR1/3/4}。

    μ/σ 来自 calib_result.json params（P2 §2 选择性判据=Sel_norm，M4 冻结口径）。
    缺任一口袋分数 → 返回 None（该分子剔除并计数）。
    """
    z = {}
    for fam in (TARGET,) + FAMILIES:
        if fam not in scores:
            return None
        z[fam] = (scores[fam] - params[fam]["mu"]) / params[fam]["sigma"]
    return {X: z[TARGET] - z[X] for X in FAMILIES}


def _permutation_test_paired(diff, n_perm, rng):
    """配对符号翻转置换检验：T = mean(diff)，双侧 p 值。"""
    diff = np.asarray(diff, dtype=np.float64)
    t_obs = np.abs(diff.mean())
    n = len(diff)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    t_perm = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((1.0 + np.sum(t_perm >= t_obs)) / (n_perm + 1.0))


def cmd_evaluate(args):
    calib_path = args.calib or os.environ.get("CALIB_RESULT_JSON") or DEFAULT_CALIB
    if not os.path.exists(calib_path):
        raise FileNotFoundError(
            f"calib 参数文件不存在: {calib_path}（--calib / env CALIB_RESULT_JSON 可覆盖）")
    with open(calib_path, "r") as f:
        params = json.load(f)["params"]

    normal_rows = _load_panel_csv(args.normal, args.score_col)
    permuted_rows = _load_panel_csv(args.permuted, args.score_col)
    common = sorted(set(normal_rows) & set(permuted_rows))
    print(f"[sanity] normal ligands={len(normal_rows)} permuted={len(permuted_rows)} "
          f"common={len(common)}")

    panels_n, panels_p = [], []
    n_incomplete = 0
    for lig in common:
        pn = _sel_norm_panel(normal_rows[lig], params)
        pp = _sel_norm_panel(permuted_rows[lig], params)
        if pn is None or pp is None:
            n_incomplete += 1
            continue
        panels_n.append(pn)
        panels_p.append(pp)
    if len(panels_n) < 10:
        raise RuntimeError(f"完整四口袋配对分子过少（{len(panels_n)}），无法做置换检验")

    rng = np.random.default_rng(args.seed)
    diff_all, per_isoform = [], {}
    for X in FAMILIES:
        d_x = np.array([pn[X] - pp[X] for pn, pp in zip(panels_n, panels_p)])
        per_isoform[X] = {
            "sel_norm_normal_mean": float(np.mean([pn[X] for pn in panels_n])),
            "sel_norm_permuted_mean": float(np.mean([pp[X] for pp in panels_p])),
            "diff_mean": float(d_x.mean()),
            "p_paired_perm": _permutation_test_paired(d_x, args.n_perm, rng),
        }
        diff_all.append(d_x)
    diff_flat = np.concatenate(diff_all)   # 池化（分子 × 三 isoform）总体检验
    p_global = _permutation_test_paired(diff_flat, args.n_perm, rng)

    verdict = "PASS" if p_global < args.alpha else "FAIL"
    report = {
        "verdict": verdict,
        "p_global": p_global,
        "alpha": args.alpha,
        "n_common_ligands": len(common),
        "n_complete_pairs": len(panels_n),
        "n_incomplete_skipped": n_incomplete,
        "n_perm": args.n_perm,
        "calib": calib_path,
        "permutation": "family_idx (B1: same pocket, permuted explicit family label)",
        "per_isoform": per_isoform,
        "note": ("FAIL -> explicit family conditioning is ineffective: stop and "
                 "report; fall back to the registered arm-C baseline; no further "
                 "runs on this configuration." if verdict == "FAIL"
                 else "family_idx conditioning shifts the Sel_norm panel "
                      "(single-seed preliminary signal); conclusion marked single-seed"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    sys.exit(0 if verdict == "PASS" else 1)


def main():
    parser = argparse.ArgumentParser(description="B1 家族条件 sanity check（置换 family_idx 本身）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--num_pockets", type=int, default=32)
    g.add_argument("--num_mols", type=int, default=50)
    g.add_argument("--batch_size", type=int, default=25)
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--neg_lmdb", default=None, help="默认 env NEG_LMDB_PATH")
    g.add_argument("--neg_labels", default="neg_labels.json")
    g.add_argument("--anno", default=None,
                   help="anno_master.csv（默认 env FGFR2_ANNO_CSV 或 ./data/anno_master.csv）")
    g.add_argument("--pocket_ids", default="", help="逗号分隔测试集索引（默认前 num_pockets 个）")
    g.add_argument("--num_steps", type=int, default=None)
    g.add_argument("--conditions", default="normal,permuted",
                   help="逗号分隔：normal / permuted（分作业并行生成或断点续跑用）")
    g.add_argument("--seed", type=int, default=2021)
    g.set_defaults(func=cmd_generate)

    e = sub.add_parser("evaluate")
    e.add_argument("--normal", required=True, help="真实 family_idx 组 dock CSV")
    e.add_argument("--permuted", required=True, help="置换 family_idx 组 dock CSV")
    e.add_argument("--calib", default=None)
    e.add_argument("--score_col", default="score", help="生产协议=score 列（G2 口径）")
    e.add_argument("--n_perm", type=int, default=10000)
    e.add_argument("--alpha", type=float, default=0.05)
    e.add_argument("--seed", type=int, default=2021)
    e.add_argument("--out", default="sanity_b1_report.json")
    e.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
