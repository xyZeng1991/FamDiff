# gen_fgfr2.py -- 论文 B 实验：B1（FamDiff-label）在真 FGFR2 口袋上生成
#
# 基于 day_c 所用脚本（2026-10-06 版）。改动清单（B 实验，2026-10-27）：
#   ① 口袋来源：subsets["test"] → subsets["train"]（B1 微调 LMDB 侧，FGFR2 家族
#      654=357+290+0+7 条中的 290 条 fgfr2 —— G5 split train 侧全量保留）；
#   ② 索引链（历史坑规避）：subset_pos i --(split["train"][i]=dataset_pos)-->
#      byte 序键表[dataset_pos]=LMDB key --(anno.idx)--> anno 行（family/source_pdb）。
#      lmdb_index_map.json 的 key 是 LMDB key 不是 position——本脚本双重核对：
#      select 阶段 index_map[key]==anno.protein_filename，generate 阶段
#      data.protein_filename==pockets.json 记录值（端到端硬断言）；
#   ③ 条件：family_idx=fgfr2 真实家族标签（1）；负锚点沿用 day_c normal 口径
#      FAMILIES[k%3]=FGFR1/FGFR3/FGFR4 轮转，锚点条目=池内该家族首个（同
#      _build_anchor_pool 语义）；num_steps/batch_size/seed 与 day_c 一致
#      （None 默认 / 12 / 2021）；
#   ④ 单条件 normal（无 permuted 臂）；输出 <out>/normal/pocket_{k:03d}/mols.sdf，
#      ligand id=p{k:03d}_m{m:03d}（k=口袋序号 0..N-1，pockets.json 记录元数据）；
#      每口袋 done.json（probe_frag 兼容）+ out/manifest_normal.json；
#      断点续跑=重跑本脚本（已满口袋跳过，容差 num_mols-3 同 day_c bak3 口径）。
#
# 子命令：
#   select   FGFR2 口袋清点+多样性选择（零 LMDB 值读取，只枚举键）→ pockets.json
#   generate 加载 ckpt 采样出 SDF（GPU）
#   verify   SDF sanitize + 口袋坐标系核对（CPU）
#
# 用法（targetdiff conda env，env 变量同 run_day_c.sh）：
#   python gen_fgfr2.py select   --out famdiff_b/pockets.json
#   python gen_fgfr2.py generate --ckpt <b1 latest.pt> --pockets-json famdiff_b/pockets.json \
#       --out ~/famdiff_b [--num-mols 50] [--limit N]   # --limit 试批用
#   python gen_fgfr2.py verify  --pockets-json famdiff_b/pockets.json --root ~/famdiff_b \
#       --ckpt <b1 latest.pt>

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = "b1"          # 含 fgfr2_model/（Day C 部署树，只读引用）
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fgfr2_model import ensure_vendor_on_path  # noqa: E402

ensure_vendor_on_path()

from fgfr2_model.contrastive_model_v4b1 import (  # noqa: E402  (B1 家族口径单一真源)
    family_label_to_idx,
    family_idx_to_name,
)

FAMILIES = ("FGFR1", "FGFR3", "FGFR4")   # 负锚点家族（day_c normal 口径，k%3 轮转）
TARGET_LABEL = "fgfr2"

DEFAULT_LMDB = "data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
DEFAULT_SPLIT = "data/split_v4b1_g5_s20260921.pt"
DEFAULT_ANNO = "anno/anno_master.csv"
DEFAULT_INDEX_MAP = "data/lmdb_index_map.json"
DEFAULT_CKPT = "b1/runs/b1_s2021/train_contrastive_v4_b1_s2021_2026_10_06__04_02_53_b1/checkpoints/latest.pt"


# ======================================================================
# select 子命令：FGFR2 口袋清点 + 多样性选择
# ======================================================================

def _load_anno(anno_csv):
    """anno_master.csv → {slot(int): row}（family_label/source_pdb/uniprot/filename）。"""
    rows = {}
    with open(anno_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                slot = int(str(row.get("idx", "")).strip())
            except ValueError:
                continue
            rows[slot] = {
                "protein_filename": (row.get("protein_filename") or "").strip(),
                "family_label": (row.get("family_label") or "").strip(),
                "source_pdb": (row.get("source_pdb") or "").strip(),
                "uniprot": (row.get("uniprot") or "").strip(),
                "in_pose_split": (row.get("in_pose_split") or "").strip().lower(),
            }
    return rows


def _byte_ordered_keys(lmdb_path):
    """枚举真实 lmdb 键 → 字节序 int 列表（= vendor PocketLigandPairDataset.keys）。

    与 check_fgfr_train_support.lmdb_key_slots 逐字一致（禁 range 假设，17587 空洞）。
    """
    import lmdb
    db = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False,
                   readahead=False, meminit=False)
    with db.begin() as txn:
        keys = [int(k) for k in txn.cursor().iternext(values=False)]
    db.close()
    return sorted(keys, key=lambda i: str(i).encode("ascii"))


def _split_values(v):
    import torch
    if torch.is_tensor(v):
        v = v.tolist()
    return [int(x) for x in v]


def cmd_select(args):
    import torch

    t0 = time.time()
    anno = _load_anno(args.anno)
    print(f"[select] anno rows={len(anno)} ({args.anno})")

    byte_keys = _byte_ordered_keys(args.lmdb)
    print(f"[select] lmdb keys={len(byte_keys)} (byte-ordered; {args.lmdb})")

    index_map = None
    if os.path.exists(args.index_map):
        with open(args.index_map) as f:
            index_map = json.load(f)["index_map"]
        print(f"[select] index_map entries={len(index_map)} ({args.index_map})")

    split = torch.load(args.split, map_location="cpu", weights_only=False)
    train_vals = _split_values(split["train"] if isinstance(split, dict) else split)
    n_test = len(_split_values(split["test"])) if isinstance(split, dict) and "test" in split else -1
    print(f"[select] split train={len(train_vals)} test={n_test} ({args.split})")

    # 索引链：subset_pos i --train_vals[i]=dataset_pos--> byte_keys[..]=lmdb key --> anno
    cands, n_fgfr_any, n_join_miss = [], 0, 0
    fam_counter = {}
    for i, v in enumerate(train_vals):
        if not (0 <= v < len(byte_keys)):
            n_join_miss += 1
            continue
        key = byte_keys[v]
        row = anno.get(key)
        if row is None:
            n_join_miss += 1
            continue
        lab = row["family_label"].lower()
        fam_counter[lab] = fam_counter.get(lab, 0) + 1
        if lab.startswith("fgfr"):
            n_fgfr_any += 1
            if lab == TARGET_LABEL:
                # 双重核对（历史坑：index_map 的 key 是 LMDB key 不是 position）
                fn_ok = True
                if index_map is not None:
                    fn_ok = index_map.get(str(key)) == row["protein_filename"]
                cands.append({
                    "subset_pos": i, "dataset_pos": v, "lmdb_key": key,
                    "protein_filename": row["protein_filename"],
                    "source_pdb": row["source_pdb"], "uniprot": row["uniprot"],
                    "in_pose_split": row["in_pose_split"], "index_map_ok": fn_ok,
                })
    print(f"[select] train family counts: {dict(sorted(fam_counter.items(), key=lambda x: -x[1]))}")
    print(f"[select] train FGFR total={n_fgfr_any} | {TARGET_LABEL} candidates={len(cands)} "
          f"| join_miss={n_join_miss}")
    n_bad = sum(1 for c in cands if not c["index_map_ok"])
    if n_bad:
        raise RuntimeError(f"index_map/protein_filename 双重核对失败 {n_bad} 条——索引语义可疑，停")
    n_side = sum(1 for c in cands if c["in_pose_split"] and c["in_pose_split"] != "train")
    if n_side:
        print(f"[select] WARNING: {n_side} 条 anno.in_pose_split != train（软核对，以 split.pt 为准）")

    if len(cands) < args.min_pockets:
        raise RuntimeError(
            f"FGFR2 候选不足：{len(cands)} < {args.min_pockets}——如实记录，勿硬造")

    # 多样性优先：不同 source_pdb 各取一条（PDB 内按 lmdb_key 升序取首个=确定性），
    # 不够 num_pockets 再按 key 序补剩余候选（重复 PDB）。
    cands.sort(key=lambda c: c["lmdb_key"])
    by_pdb = {}
    for c in cands:
        by_pdb.setdefault(c["source_pdb"], []).append(c)
    picked, used = [], set()
    for pdb in sorted(by_pdb, key=lambda p: by_pdb[p][0]["lmdb_key"]):
        if len(picked) >= args.num_pockets:
            break
        picked.append(by_pdb[pdb][0])
        used.add(by_pdb[pdb][0]["lmdb_key"])
    for c in cands:
        if len(picked) >= args.num_pockets:
            break
        if c["lmdb_key"] not in used:
            picked.append(c)
            used.add(c["lmdb_key"])
    for k, c in enumerate(picked):
        c["pocket_idx"] = k
    n_distinct_pdb = len({c["source_pdb"] for c in picked})
    print(f"[select] picked {len(picked)} pockets | distinct PDB={n_distinct_pdb} | "
          f"distinct uniprot={len({c['uniprot'] for c in picked})}")
    print(f"[select] PDB list: {[c['source_pdb'] for c in picked]}")

    out = {
        "meta": {
            "lmdb": args.lmdb, "split": args.split, "anno": args.anno,
            "index_map": args.index_map, "family_target": TARGET_LABEL,
            "n_train": len(train_vals), "n_fgfr_any_train": n_fgfr_any,
            "n_fgfr2_candidates": len(cands), "join_miss": n_join_miss,
            "num_pockets": len(picked), "distinct_pdb": n_distinct_pdb,
            "generated_at": time.strftime("%F %T"), "elapsed_s": round(time.time() - t0, 1),
        },
        "pockets": picked,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[select] → {args.out} (elapsed {time.time()-t0:.0f}s)")


# ======================================================================
# ======================================================================

def _build_anchor_pool(neg_lmdb, neg_labels, max_prot_atoms=None):
    """负锚点池：{family: 蛋白侧张量字典}——逐字抄自 Day C 部署版 sanity 脚本。"""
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


def _sample_pocket(model, data, num_mols, batch_size, device, neg_entry,
                   num_steps=None, sample_num_atoms="prior", family_idx=None):
    """单口袋批量采样——逐字抄自 Day C 部署版 sanity 脚本。"""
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
                family_idx=fam_t,
            )
            ligand_cum = np.cumsum([0] + ligand_num_atoms)
            pos = r["pos"].cpu().numpy()
            v = r["v"].cpu().numpy()
            all_pos += [pos[ligand_cum[k]:ligand_cum[k + 1]] for k in range(n_data)]
            all_v += [v[ligand_cum[k]:ligand_cum[k + 1]] for k in range(n_data)]
    return all_pos, all_v


def _pocket_protein_filename(data):
    pf = getattr(data, "protein_filename", None)
    if pf is None:
        try:
            pf = data["protein_filename"]
        except Exception:
            pf = None
    return pf


def cmd_generate(args):
    import torch
    from torch_geometric.transforms import Compose
    import utils.misc as misc
    import utils.transforms as trans
    from datasets import get_dataset
    from fgfr2_model.contrastive_model_v4b1 import ContrastiveScoreModel
    from fgfr2_model.triple_dataset_v4b1 import FamilyAnnotationTable, _featurize_neg_protein

    misc.seed_all(args.seed)
    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    config = ckpt["config"]

    condition_config = ckpt.get("condition_config", None) or config.get("condition", None)
    mode = str((condition_config or {}).get("mode", "contrastive"))
    version = int((condition_config or {}).get("version", 1))
    assert mode == "contrastive", f"ckpt condition.mode={mode}——B 实验需 contrastive"
    assert version == 4, f"B1 需要 condition.version=4 ckpt（实得 {version}）"
    print(f"[gen] ckpt={args.ckpt} iteration={ckpt.get('iteration', -1)} "
          f"condition={mode}/v{version}")

    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = config.data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    transform = Compose([protein_featurizer, ligand_featurizer, trans.FeaturizeLigandBond()])

    _, subsets = get_dataset(config=config.data, transform=transform)
    train_set = subsets["train"]                       # ★ B 实验：train 侧（FGFR2 在此）
    print(f"[gen] train subset size={len(train_set)}")

    model = ContrastiveScoreModel(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        condition_config=condition_config,
    ).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    neg_lmdb = args.neg_lmdb or os.environ.get("NEG_LMDB_PATH")
    assert neg_lmdb, "需要 --neg-lmdb 或 env NEG_LMDB_PATH"
    anchors = _build_anchor_pool(neg_lmdb, args.neg_labels)
    for fam, entry in anchors.items():
        entry["feat"] = _featurize_neg_protein(
            entry["element"], entry["atom_to_aa_type"], entry["is_backbone"])
    print(f"[gen] neg anchors: {[(f, int(anchors[f]['idx'])) for f in FAMILIES]}")

    with open(args.pockets_json) as f:
        pockets = json.load(f)["pockets"]
    if args.limit:
        pockets = pockets[:args.limit]
    n = len(pockets)

    fam_idx_fgfr2 = family_label_to_idx(TARGET_LABEL.upper())
    assert fam_idx_fgfr2 == family_label_to_idx(TARGET_LABEL)
    print(f"[gen] family_idx({TARGET_LABEL})={fam_idx_fgfr2} "
          f"({family_idx_to_name(fam_idx_fgfr2)}) | pockets={n} | num_mols={args.num_mols}")

    # 端到端索引核对：data.protein_filename 必须与 pockets.json 记录逐字一致，
    # 且 anno join 家族==fgfr2（防 position/key 语义漂移——历史坑硬门）
    table = FamilyAnnotationTable(os.environ.get("FGFR2_ANNO_CSV", DEFAULT_ANNO))
    for k, p in enumerate(pockets):
        data = train_set[p["subset_pos"]]
        pf = _pocket_protein_filename(data)
        assert pf == p["protein_filename"], (
            f"口袋 {k} 索引漂移：data.protein_filename={pf} != "
            f"pockets.json={p['protein_filename']}（subset_pos={p['subset_pos']}）")
        f_idx = table.lookup(pf)
        assert f_idx == fam_idx_fgfr2, (
            f"口袋 {k} 家族不是 {TARGET_LABEL}: {family_idx_to_name(f_idx)} ({pf})")
    print(f"[gen] 端到端索引+家族核对通过（{n} 口袋全部 fgfr2，filename 逐字一致）")

    from rdkit import Chem
    from rdkit.Chem import SDWriter
    from utils.reconstruct import reconstruct_from_generated, MolReconsError

    anchor_fam = [FAMILIES[k % 3] for k in range(n)]     # day_c normal 口径
    manifest = []
    t_start = time.time()
    for k, p in enumerate(pockets):
        out_dir = Path(args.out) / "normal" / f"pocket_{k:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        sdf_path = out_dir / "mols.sdf"
        if sdf_path.exists():
            with open(sdf_path, "rb") as f:
                n_have = sum(1 for _ in Chem.ForwardSDMolSupplier(f, sanitize=False))
            if n_have >= max(1, args.num_mols - 3):
                manifest.append({
                    "pocket_idx": k, "subset_pos": p["subset_pos"],
                    "lmdb_key": p["lmdb_key"], "protein_filename": p["protein_filename"],
                    "source_pdb": p["source_pdb"], "uniprot": p["uniprot"],
                    "family_idx": fam_idx_fgfr2, "family_label": TARGET_LABEL,
                    "neg_family": anchor_fam[k], "neg_pool_idx": int(anchors[anchor_fam[k]]["idx"]),
                    "ligand_prefix": f"p{k:03d}", "n_generated": n_have,
                    "n_reconstructed": n_have, "n_recon_fail": 0,
                    "sdf": str(sdf_path), "skipped_existing": True,
                })
                print(f"[gen] skip existing pocket {k:03d} ({p['source_pdb']}, {n_have} mols)", flush=True)
                with open(out_dir / "done.json", "w") as f:   # probe_frag 兼容（续跑口径）
                    json.dump({"n_generated": n_have, "n_valid": n_have,
                               "n_frag_filtered": 0, "n_recon_fail": 0}, f)
                continue

        data = train_set[p["subset_pos"]]
        entry = anchors[anchor_fam[k]]
        all_pos, all_v = _sample_pocket(
            model, data, args.num_mols, args.batch_size, args.device, entry,
            num_steps=args.num_steps, family_idx=fam_idx_fgfr2)
        mol_files, n_recon_fail = [], 0
        writer = SDWriter(str(sdf_path))
        for m, (pos, v) in enumerate(zip(all_pos, all_v)):
            ligand_id = f"p{k:03d}_m{m:03d}"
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
                print(f"[gen] reconstruct failed {ligand_id}: {e}")
        writer.close()
        # done.json（probe_frag 兼容；n_frag_filtered ← n_recon_fail 上界代理，同 day_c）
        with open(out_dir / "done.json", "w") as f:
            json.dump({"n_generated": len(all_pos), "n_valid": len(mol_files),
                       "n_frag_filtered": n_recon_fail, "n_recon_fail": n_recon_fail}, f)
        manifest.append({
            "pocket_idx": k, "subset_pos": p["subset_pos"], "lmdb_key": p["lmdb_key"],
            "protein_filename": p["protein_filename"], "source_pdb": p["source_pdb"],
            "uniprot": p["uniprot"], "family_idx": fam_idx_fgfr2,
            "family_label": TARGET_LABEL, "neg_family": anchor_fam[k],
            "neg_pool_idx": int(entry["idx"]), "ligand_prefix": f"p{k:03d}",
            "n_generated": len(all_pos), "n_reconstructed": len(mol_files),
            "n_recon_fail": n_recon_fail, "sdf": str(sdf_path),
        })
        el = time.time() - t_start
        eta = (n - k - 1) * (el / (k + 1))
        print(f"[gen] pocket {k:03d} ({p['source_pdb']}): {len(mol_files)}/{len(all_pos)} mols "
              f"(neg={anchor_fam[k]}) | {k+1}/{n} elapsed={el/60:.1f}min eta={eta/60:.1f}min", flush=True)

    out_path = Path(args.out) / "manifest_normal.json"
    if out_path.exists():   # 断点续跑合并
        try:
            old = json.load(open(out_path))
            seen = {e["pocket_idx"] for e in manifest}
            for e in old.get("entries", []):
                if e.get("condition", "normal") == "normal" and e["pocket_idx"] not in seen:
                    manifest.append(e)
            manifest.sort(key=lambda e: e["pocket_idx"])
        except (ValueError, KeyError):
            pass
    with open(out_path, "w") as f:
        json.dump({"ckpt": args.ckpt, "num_pockets": n, "num_mols": args.num_mols,
                   "seed": args.seed, "conditions": ["normal"],
                   "pocket_source": "train-LMDB FGFR2 (subset_pos via split_v4b1_g5_s20260921)",
                   "entries": manifest}, f, indent=1)
    print(f"[gen] generate 完成 → {out_path}（entries={len(manifest)}，总耗时 "
          f"{(time.time()-t_start)/60:.1f}min）")


# ======================================================================
# verify 子命令：SDF sanitize + 口袋坐标系核对（CPU）
# ======================================================================

def cmd_verify(args):
    import torch
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    from torch_geometric.transforms import Compose
    import utils.transforms as trans
    from datasets import get_dataset
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)
    transform = Compose([protein_featurizer, ligand_featurizer, trans.FeaturizeLigandBond()])
    _, subsets = get_dataset(config=config.data, transform=transform)
    train_set = subsets["train"]

    with open(args.pockets_json) as f:
        pockets = json.load(f)["pockets"]
    if args.limit:
        pockets = pockets[:args.limit]

    report, n_total, n_ok_mols, n_fail_sanitize = [], 0, 0, 0
    max_off_all, min_dist_all = 0.0, float("inf")
    for p in pockets:
        k = p["pocket_idx"]
        sdf = Path(args.root) / "normal" / f"pocket_{k:03d}" / "mols.sdf"
        if not sdf.exists():
            report.append({"pocket_idx": k, "source_pdb": p["source_pdb"], "error": "no_sdf"})
            continue
        data = train_set[p["subset_pos"]]
        prot_pos = data.protein_pos.numpy()
        prot_c = prot_pos.mean(axis=0)
        recs = [m for m in Chem.SDMolSupplier(str(sdf), sanitize=True, removeHs=False)]
        n_none = sum(1 for m in recs if m is None)
        offs, dmins = [], []
        for m in recs:
            if m is None:
                continue
            conf = m.GetConformer()
            lp = np.array(conf.GetPositions())
            offs.append(float(np.linalg.norm(lp.mean(axis=0) - prot_c)))
            d = np.linalg.norm(lp[:, None, :] - prot_pos[None, :, :], axis=-1)
            dmins.append(float(d.min()))
        n_mols = len(recs)
        n_total += n_mols
        n_ok_mols += n_mols - n_none
        n_fail_sanitize += n_none
        if offs:
            max_off_all = max(max_off_all, max(offs))
            min_dist_all = min(min_dist_all, min(dmins))
        report.append({
            "pocket_idx": k, "source_pdb": p["source_pdb"],
            "subset_pos": p["subset_pos"],
            "n_records": n_mols, "n_sanitize_fail": n_none,
            "centroid_offset_max_a": round(max(offs), 2) if offs else None,
            "min_prot_lig_dist_a": round(min(dmins), 2) if dmins else None,
        })
        print(f"[verify] pocket {k:03d} ({p['source_pdb']}): {n_mols-n_none}/{n_mols} sanitized | "
              f"centroid_off_max={report[-1]['centroid_offset_max_a']}A | "
              f"min_prot_lig_dist={report[-1]['min_prot_lig_dist_a']}A", flush=True)

    summary = {
        "n_pockets": len(report), "n_records": n_total,
        "n_sanitized": n_ok_mols, "n_sanitize_fail": n_fail_sanitize,
        "centroid_offset_max_a": round(max_off_all, 2) if max_off_all else None,
        "min_prot_lig_dist_a": round(min_dist_all, 2) if min_dist_all != float("inf") else None,
        "pockets": report,
        "verdict": "PASS" if (n_total > 0 and n_fail_sanitize <= 0.05 * n_total) else "FAIL",
    }
    out = Path(args.root) / ("verify_trial.json" if args.limit else "verify.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[verify] {summary['verdict']}: pockets={summary['n_pockets']} "
          f"records={n_total} sanitized={n_ok_mols} fail={n_fail_sanitize} | "
          f"centroid_off_max={summary['centroid_offset_max_a']}A "
          f"min_prot_lig_dist={summary['min_prot_lig_dist_a']}A → {out}")


def main():
    ap = argparse.ArgumentParser(description="B 实验：B1 在真 FGFR2 口袋生成（day_c 协议）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("select")
    s.add_argument("--lmdb", default=DEFAULT_LMDB)
    s.add_argument("--split", default=DEFAULT_SPLIT)
    s.add_argument("--anno", default=DEFAULT_ANNO)
    s.add_argument("--index-map", default=DEFAULT_INDEX_MAP)
    s.add_argument("--out", default="famdiff_b/pockets.json")
    s.add_argument("--num-pockets", type=int, default=32)
    s.add_argument("--min-pockets", type=int, default=8)
    s.set_defaults(func=cmd_select)

    g = sub.add_parser("generate")
    g.add_argument("--ckpt", default=DEFAULT_CKPT)
    g.add_argument("--pockets-json", default="famdiff_b/pockets.json")
    g.add_argument("--out", default="famdiff_b")
    g.add_argument("--num-mols", type=int, default=50)
    g.add_argument("--batch-size", type=int, default=12)
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--seed", type=int, default=2021)
    g.add_argument("--neg-lmdb", default=None)
    g.add_argument("--neg-labels", default="data/p2_neg_staging/raw/neg_labels.json")
    g.add_argument("--num-steps", type=int, default=None)
    g.add_argument("--limit", type=int, default=0, help="仅前 N 个口袋（试批）")
    g.set_defaults(func=cmd_generate)

    v = sub.add_parser("verify")
    v.add_argument("--ckpt", default=DEFAULT_CKPT)
    v.add_argument("--pockets-json", default="famdiff_b/pockets.json")
    v.add_argument("--root", default="famdiff_b")
    v.add_argument("--limit", type=int, default=0)
    v.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
