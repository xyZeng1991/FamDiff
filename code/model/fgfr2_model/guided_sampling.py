# fgfr2_model/guided_sampling.py
#
# P2 方案 B —— 采样侧负设计引导（DiffSBDD 类迭代引导范式的务实两轮简化）。
# 与主创新（训练侧对比编码，contrastive_model.py）解耦：本模块只用已训练好的
# vendor TargetDiff 主线 ckpt（不改训练、不改 vendor），在推理期做两轮
# oracle 引导采样：
#   第 1 轮  常规无条件采样 100/口袋；测试口袋 = test_set[0:32]，与
#            sanity_permutation_test 相同口径，G3' 三臂可比；
#   面板打分  每分子对 FGFR1/2/3/4 四受体 global dock → score → optimize，
#            记录 minimize 列；Sel_norm = z_FGFR2 − z_X（μσ 用 calib 口径）；
#   引导信号  每口袋按 Sel_scalar（三 isoform Sel_norm 均值，越小越好）取
#            top-50% 作引导正例池；
#   第 2 轮  再采 100/口袋，以正例池为参考重排序（ECFP4 相似度 × 池内
#            Sel 优势加权）→ top-50 = 方案 B 引导组；
#   对照组   第 1 轮 valid 分子中随机 50/口袋 = 无引导对照（同模型同量）。
#
# ⚠️ 如实记录的简化偏离（相对 DiffSBDD 迭代引导原范式）：
#   1. 第二轮为"以正例池为参考的重排序选择"，不是对逆扩散过程本身的
#      条件引导（vendor TargetDiff 无 inpainting/引导 API，不改 vendor），
#      即两轮选择式引导。
#   2. 面板对接 exhaustiveness 默认 4（生产口径 ex=8 的算力折半版；μσ 校准
#      值沿用 ex=8 口径）——引导组与对照组全程同协议，组内配对比较有效，
#      跨研究绝对值比较需注明。
#   3. 采样种子单轨（r1=2021 / r2=3021 基准）——首批预览数据；统计红线的
#      3 种子扩展待批量化阶段补齐。
#
# 运行环境约定：
#   主进程（sample/select/summarize/run-shard）：conda targetdiff（torch）；
#   dock-panel 子进程：/dev/shm/envs/dock/bin/python（vina+rdkit，无 torch）；
#   ——因此本文件顶层只 import 标准库 + numpy，重依赖全部函数内延迟导入。
#
# 编排入口（每 GPU 作业一个 shard）：
#   python fgfr2_model/guided_sampling.py run-shard --pockets 0,1,...,10 \
#       --root /data/home/$USER/run/data/armB_gen --shard-name s0

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_ROOT = "/data/home/$USER/run/data/armB_gen"
DEFAULT_CKPT = ("/data/home/$USER/run/vendor/targetdiff/logs_diffusion_full/"
                "training_fgfr2_full_2026_08_23__14_55_45_fgfr2_full_s2021/"
                "checkpoints/380000.pt")
DEFAULT_DOCK_PY = "/dev/shm/envs/dock/bin/python"
DEFAULT_OBABEL = "/data/home/$USER/run/miniforge3/envs/targetdiff/bin/obabel"
CD_POCKETS = "/data/home/$USER/run/data/crossdocked_pocket10"

FAMILIES = ("FGFR1", "FGFR2", "FGFR3", "FGFR4")
OFF_TARGETS = ("FGFR1", "FGFR3", "FGFR4")
TARGET = "FGFR2"
FGFR3_BOX = ([27.55, 3.62, 35.82], [15.8, 19.0, 23.4])

REC_PDB = {
    "FGFR1": os.path.join(CD_POCKETS, "FGFR1_HUMAN_456_766_0", "1agw_A_rec.pdb"),
    "FGFR2": os.path.join(CD_POCKETS, "FGFR2_HUMAN_455_769_0", "1oec_A_rec.pdb"),
    "FGFR3": None,
    "FGFR4": os.path.join(CD_POCKETS, "FGFR4_HUMAN_444_753_0", "4qqj_A_rec.pdb"),
}
REF_DIR = {
    "FGFR1": os.path.join(CD_POCKETS, "FGFR1_HUMAN_456_766_0"),
    "FGFR2": os.path.join(CD_POCKETS, "FGFR2_HUMAN_455_769_0"),
    "FGFR4": os.path.join(CD_POCKETS, "FGFR4_HUMAN_444_753_0"),
}

CALIB_FALLBACK = {
    "FGFR1": {"mu": -7.5619, "sigma": 0.6582},
    "FGFR2": {"mu": -9.0514, "sigma": 0.7671},
    "FGFR3": {"mu": -9.1981, "sigma": 0.7937},
    "FGFR4": {"mu": -7.3291, "sigma": 0.4695},
}

GROUP_DIR = {"r1": "round1", "r2": "round2", "guided": "guided",
             "control": "control"}


def load_calib(root):
    path = Path(root) / "calib" / "calib_result.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)["params"], str(path)
    return {k: dict(v) for k, v in CALIB_FALLBACK.items()}, "embedded_fallback"


def pocket_dir(root, group, pid):
    return Path(root) / GROUP_DIR[group] / f"pocket_{pid:03d}"


def read_done_ligands(root, group, receptor, pid):
    done = set()
    pattern = os.path.join(root, "dock", "parts",
                           f"{group}_{receptor}_p{pid:03d}_s*.csv")
    for path in glob.glob(pattern):
        try:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("ligand"):
                        done.add(row["ligand"])
        except OSError:
            pass
    return done


def pocket_of(ligand_id):
    return int(ligand_id.split("_")[0][3:])


def sel_norm_panel(scores, params):
    z = {}
    for fam in FAMILIES:
        if fam not in scores or scores[fam] is None:
            return None
        z[fam] = (scores[fam] - params[fam]["mu"]) / params[fam]["sigma"]
    return {X: z[TARGET] - z[X] for X in OFF_TARGETS}


def sel_scalar(panel):
    if panel is None:
        return None
    return float(np.mean([panel[X] for X in OFF_TARGETS]))


def permutation_test_paired(diff, n_perm, rng):
    diff = np.asarray(diff, dtype=np.float64)
    if len(diff) == 0:
        return float("nan")
    t_obs = abs(diff.mean())
    n = len(diff)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    t_perm = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((1.0 + np.sum(t_perm >= t_obs)) / (n_perm + 1.0))


def mann_whitney_u(a, b):
    from math import erf
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    sortedv = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sortedv[j + 1] == sortedv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    ra = ranks[:len(a)].sum()
    u1 = ra - len(a) * (len(a) + 1) / 2.0
    u = min(u1, len(a) * len(b) - u1)
    mu = len(a) * len(b) / 2.0
    n1, n2 = len(a), len(b)
    sigma = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    z = (u - mu) / sigma if sigma > 0 else 0.0
    p = 1.0 - erf(abs(z) / np.sqrt(2.0))
    return float(u), float(max(min(1.0, p), 2.0 / (n1 * n2 + 1.0)))


# ======================================================================
# sample —— vendor TargetDiff 无条件采样（复刻 scripts/sample_diffusion.py
# 的批循环，去掉轨迹保存；无负条件——B 的两臂均用纯主线模型）
# ====================================================================

def _sample_pocket(model, data, num_mols, batch_size, device):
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
        with torch.no_grad():
            batch_protein = batch.protein_element_batch
            pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy())
            ligand_num_atoms = [int(atom_num.sample_atom_num(pocket_size)) for _ in range(n_data)]
            batch_ligand = torch.repeat_interleave(
                torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            center_pos = scatter_mean(batch.protein_pos, batch_protein, dim=0)
            batch_center_pos = center_pos[batch_ligand]
            init_ligand_pos = batch_center_pos + torch.randn_like(batch_center_pos)
            uniform_logits = torch.zeros(len(batch_ligand), model.num_classes).to(device)
            init_ligand_v = log_sample_categorical(uniform_logits)
            r = model.sample_diffusion(
                protein_pos=batch.protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch_protein,
                init_ligand_pos=init_ligand_pos,
                init_ligand_v=init_ligand_v,
                batch_ligand=batch_ligand,
                num_steps=None,
                center_pos_mode="protein",
            )
            ligand_cum = np.cumsum([0] + ligand_num_atoms)
            pos = r["pos"].cpu().numpy()
            v = r["v"].cpu().numpy()
            all_pos += [pos[ligand_cum[k]:ligand_cum[k + 1]] for k in range(n_data)]
            all_v += [v[ligand_cum[k]:ligand_cum[k + 1]] for k in range(n_data)]
    return all_pos, all_v


class _Sampler:
    def __init__(self, ckpt_path, device):
        import torch
        from torch_geometric.transforms import Compose
        import utils.misc as misc
        import utils.transforms as trans
        from datasets import get_dataset
        from models.molopt_score_model import ScorePosNet3D

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        config = ckpt["config"]
        self.ligand_atom_mode = config.data.transform.ligand_atom_mode
        protein_featurizer = trans.FeaturizeProteinAtom()
        ligand_featurizer = trans.FeaturizeLigandAtom(self.ligand_atom_mode)
        transform = Compose([protein_featurizer, ligand_featurizer,
                             trans.FeaturizeLigandBond()])
        _, subsets = get_dataset(config=config.data, transform=transform)
        self.test_set = subsets["test"]
        self.model = ScorePosNet3D(
            config.model,
            protein_atom_feature_dim=protein_featurizer.feature_dim,
            ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.device = device
        self.misc = misc
        self.transforms = trans

    def sample_pocket(self, round_tag, pid, num_mols, root, seed,
                      batch_size=50):
        out_dir = pocket_dir(root, "r1" if round_tag == 1 else "r2", pid)
        out_dir.mkdir(parents=True, exist_ok=True)
        sdf_path = out_dir / "mols.sdf"
        done_path = out_dir / "done.json"
        if done_path.exists():
            with open(done_path) as f:
                return json.load(f)
        from rdkit import Chem
        from utils.reconstruct import reconstruct_from_generated, MolReconsError
        self.misc.seed_all(seed)
        data = self.test_set[pid]
        import torch as _torch
        bs = batch_size
        for _attempt in range(5):
            try:
                all_pos, all_v = _sample_pocket(
                    self.model, data, num_mols, bs, self.device)
                break
            except _torch.cuda.OutOfMemoryError:
                _torch.cuda.empty_cache()
                new_bs = max(5, bs // 2)
                if new_bs == bs:
                    raise
                print(f"[sample] OOM r{round_tag} p{pid:03d}: batch "
                      f"{bs} -> {new_bs}, retry", flush=True)
                bs = new_bs
        else:
            raise RuntimeError(f"sampling OOM even at batch {bs}")
        prefix = f"r{round_tag}p{pid:03d}"
        tmp_path = out_dir / "mols.sdf.tmp"
        n_valid, n_frag, n_fail = 0, 0, 0
        writer = Chem.SDWriter(str(tmp_path))
        ligand_ids = []
        for m_idx, (pos, v) in enumerate(zip(all_pos, all_v)):
            ligand_id = f"{prefix}_m{m_idx:03d}"
            try:
                atomic_nums = self.transforms.get_atomic_number_from_index(
                    v, self.ligand_atom_mode)
                aromatic = None
                if self.ligand_atom_mode in ("add_aromatic", "full"):
                    aromatic = self.transforms.is_aromatic_from_index(
                        v, self.ligand_atom_mode)
                mol = reconstruct_from_generated(pos.astype(np.float64),
                                                 atomic_nums, aromatic=aromatic)
                if mol is None:
                    raise MolReconsError("None mol")
            except Exception:
                n_fail += 1
                continue
            smiles = Chem.MolToSmiles(mol)
            if "." in smiles:
                n_frag += 1
                continue
            mol.SetProp("_Name", ligand_id)
            writer.write(mol)
            ligand_ids.append(ligand_id)
            n_valid += 1
        writer.close()
        os.replace(tmp_path, sdf_path)
        info = {"pocket_id": pid, "round": round_tag, "seed": seed,
                "n_generated": len(all_pos), "n_valid": n_valid,
                "n_frag_filtered": n_frag, "n_recon_fail": n_fail,
                "batch_size": bs, "vendor_root": os.environ.get(
                    "FGFR2_VENDOR_ROOT", "shared"),
                "sdf": str(sdf_path), "ligand_ids": ligand_ids}
        with open(done_path, "w") as f:
            json.dump(info, f, indent=1)
        return info



def _parse_pockets(spec):
    """Parse pocket spec: '0-3' (range), '0,1,2', '0 1 2'. Range form is
    sbatch --export-safe (no commas -- batch splits CSV exports on commas)."""
    out = []
    for tok in re.split(r"[,\s]+", spec.strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", tok)
        if m:
            out.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            out.append(int(tok))
    return out

def _bootstrap_pkg_path():
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)


def cmd_sample(args):
    _bootstrap_pkg_path()
    from fgfr2_model import ensure_vendor_on_path
    ensure_vendor_on_path()
    sampler = _Sampler(args.ckpt, args.device)
    pockets = _parse_pockets(args.pockets)
    for pid in pockets:
        seed = args.seed * 1000 + pid
        info = sampler.sample_pocket(args.round, pid, args.num_mols,
                                     args.root, seed,
                                     batch_size=args.batch_size)
        print(f"[sample] r{args.round} p{pid:03d}: {info['n_valid']}/"
              f"{info['n_generated']} valid (frag {info['n_frag_filtered']}, "
              f"recon {info['n_recon_fail']})", flush=True)


# ======================================================================
# dock-panel —— 四受体面板打分（dock 环境：vina+rdkit，无 torch）
# 协议 = calib_dock.py 的 global dock → best pose → score → optimize，
# 记录 minimize 列；exhaustiveness 默认 4（见文件头偏离记录 #2）。
# ====================================================================

def box_from_sdf(sdf):
    from rdkit import Chem
    m = Chem.MolFromMolFile(sdf, sanitize=False)
    if m is None:
        return None
    c = m.GetConformer()
    pts = np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y,
                     c.GetAtomPosition(i).z] for i in range(m.GetNumAtoms())])
    ctr = ((pts.max(0) + pts.min(0)) / 2).tolist()
    size = np.minimum(pts.max(0) - pts.min(0) + 8.0, 26.0).tolist()
    return ctr, size


def _ensure_rec_pdbqt(rec, cache_dir, fgfr3_pdb):
    os.makedirs(cache_dir, exist_ok=True)
    pdbqt = os.path.join(cache_dir, f"rec_{rec}.pdbqt")
    if os.path.exists(pdbqt) and os.path.getsize(pdbqt) > 0:
        return pdbqt
    src = fgfr3_pdb if rec == "FGFR3" else REC_PDB[rec]
    r = subprocess.run([os.environ.get("ARM_B_OBABEL", DEFAULT_OBABEL),
                        "-ipdb", src, "-opdbqt", "-O", pdbqt, "-xr"],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not os.path.exists(pdbqt):
        raise RuntimeError(f"receptor pdbqt build fail {rec}: {r.stderr[-300:]}")
    return pdbqt


def _dock_one(v, name, molblock, tgt, tmp, obabel, ex, n_poses):
    tag = f"{tgt}_{name}_{os.getpid()}"
    sdf = os.path.join(tmp, tag + ".sdf")
    pq = os.path.join(tmp, tag + ".pdbqt")
    pose = os.path.join(tmp, "pose_" + tag + ".pdbqt")
    try:
        with open(sdf, "w") as f:
            f.write(molblock)
        r = subprocess.run([obabel, "-isdf", sdf, "-opdbqt", "-O", pq,
                            "--partialcharge", "gasteiger"],
                           capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            return (name, tgt, "", "", "obabel_fail")
        v.set_ligand_from_file(pq)
        try:
            v.dock(exhaustiveness=ex, n_poses=n_poses)
        except TypeError:
            v.dock()
        de = float(v.energies(n_poses=1)[0][0])
        try:
            v.write_pose(pose, overwrite=True)
        except TypeError:
            v.write_pose(pose)
        v.set_ligand_from_file(pose)
        sc = float(v.score()[0])
        mn = float(v.optimize()[0])
        return (name, tgt, "%.3f" % de, "%.3f" % sc, "%.3f" % mn)
    except Exception as e:
        return (name, tgt, "", "", "err:%s" % type(e).__name__)
    finally:
        for f in (sdf, pq, pose):
            try:
                os.remove(f)
            except OSError:
                pass


def cmd_dock_panel(args):
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    root = args.root
    pid = args.pocket
    sdf_path = pocket_dir(root, args.group, pid) / "mols.sdf"
    if not sdf_path.exists():
        print(f"[dock-panel] missing {sdf_path}", flush=True)
        return 1
    ligands = []
    with open(sdf_path, "rb") as f:
        for m in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False):
            if m is None:
                continue
            name = m.GetProp("_Name") if m.HasProp("_Name") else None
            if name:
                ligands.append((name, Chem.MolToMolBlock(m)))
    ligands.sort(key=lambda x: x[0])
    mine = ligands[args.slice::args.nslices]
    if not mine:
        print(f"[dock-panel] {args.group} p{pid:03d} slice {args.slice} empty",
              flush=True)
        return 0

    obabel = os.environ.get("ARM_B_OBABEL", DEFAULT_OBABEL)
    cache_dir = os.path.join(args.tmpdir, "rec")
    fgfr3_pdb = os.path.join(root, "rec", "4k33_rec.pdb")
    parts_dir = os.path.join(root, "dock", "parts")
    logs_dir = os.path.join(root, "dock", "logs")
    for d in (parts_dir, logs_dir, args.tmpdir):
        os.makedirs(d, exist_ok=True)
    tmp = os.path.join(args.tmpdir,
                       f"{args.group}_p{pid:03d}_s{args.slice}_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)

    from vina import Vina
    for rec in [x.strip() for x in args.receptors.split(",") if x.strip()]:
        part = os.path.join(
            parts_dir, f"{args.group}_{rec}_p{pid:03d}_s{args.slice}.csv")
        if not (os.path.exists(part) and os.path.getsize(part) > 0):
            with open(part, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["ligand", "receptor", "dock_e", "score", "minimize"])
        done = read_done_ligands(root, args.group, rec, pid)
        todo = [(n, mb) for n, mb in mine if n not in done]
        print(f"[dock-panel] {args.group} p{pid:03d} {rec} s{args.slice}"
              f"/{args.nslices}: {len(todo)} todo ({len(mine)} mine)", flush=True)
        if not todo:
            continue
        if rec == "FGFR3":
            box = FGFR3_BOX
        else:
            ref_ligs = sorted(glob.glob(os.path.join(REF_DIR[rec], "*_lig_*.sdf")))
            box = box_from_sdf(ref_ligs[0])
        rec_pdbqt = _ensure_rec_pdbqt(rec, cache_dir, fgfr3_pdb)
        v = Vina(sf_name="vina", cpu=args.vina_cpu, verbosity=0)
        v.set_receptor(rigid_pdbqt_filename=rec_pdbqt)
        v.compute_vina_maps(center=box[0], box_size=box[1])
        t0 = time.time()
        for i, (name, molblock) in enumerate(todo):
            row = _dock_one(v, name, molblock, rec, tmp, obabel,
                            args.exhaustiveness, args.n_poses)
            with open(part, "a", newline="") as f:
                csv.writer(f).writerow(row)
                f.flush()
            if (i + 1) % 10 == 0:
                el = time.time() - t0
                print(f"[dock-panel] {args.group} p{pid:03d} {rec} s{args.slice}"
                      f" {i + 1}/{len(todo)} elapsed={el:.0f}s "
                      f"rate={(i + 1) / el:.3f}/s", flush=True)
    print(f"[dock-panel] DONE {args.group} p{pid:03d} s{args.slice}", flush=True)
    return 0


# ======================================================================
# select —— 引导信号构建 + 两轮选择式引导 + 对照池
# ====================================================================

def _load_panel_rows(root, group):
    rows = {}
    for path in sorted(glob.glob(os.path.join(root, "dock", "parts",
                                              f"{group}_*.csv"))):
        rec = os.path.basename(path).split("_")[1]
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                lig = row.get("ligand")
                if not lig or row.get("minimize", "") == "":
                    continue
                try:
                    val = float(row["minimize"])
                except ValueError:
                    continue
                rows.setdefault(lig, {}).setdefault(rec, val)
    return rows


def _read_sdf_mols(path):
    from rdkit import Chem
    mols = {}
    if not Path(path).exists():
        return mols
    with open(path, "rb") as f:
        for m in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False):
            if m is None:
                continue
            if m.HasProp("_Name"):
                mols[m.GetProp("_Name")] = m
    return mols


def _write_subset(mols, ids, out_path):
    from rdkit import Chem
    tmp = str(out_path) + ".tmp"
    writer = Chem.SDWriter(tmp)
    for lig in ids:
        if lig in mols:
            writer.write(mols[lig])
    writer.close()
    os.replace(tmp, out_path)


def _ecfp_bits(mol):
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return set(gen.GetFingerprint(mol).GetOnBits())


def _tanimoto(a, b):
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def _merge_manifest(path, manifest):
    """Merge entries by pocket_id instead of clobbering (lesson 21:
    resharded runs must not lose earlier shards' selection entries)."""
    p = Path(path)
    if p.exists():
        try:
            with open(p) as f:
                old = json.load(f)
            seen = {e["pocket_id"]: e for e in manifest["entries"]}
            for e in old.get("entries", []):
                if e["pocket_id"] not in seen:
                    manifest["entries"].append(e)
            manifest["entries"].sort(key=lambda e: e["pocket_id"])
        except (ValueError, KeyError):
            pass
    with open(p, "w") as f:
        json.dump(manifest, f, indent=1)


def select_pocket(root, pid, params, num_final, pool_frac, rng):
    r1_dir = pocket_dir(root, "r1", pid)
    r2_dir = pocket_dir(root, "r2", pid)
    with open(r1_dir / "done.json") as f:
        r1_info = json.load(f)
    with open(r2_dir / "done.json") as f:
        r2_info = json.load(f)

    panel = _load_panel_rows(root, "r1")
    sel_by_lig = {}
    for lig in r1_info["ligand_ids"]:
        p = sel_norm_panel(panel.get(lig, {}), params)
        if p is not None:
            sel_by_lig[lig] = {"panel": p, "scalar": sel_scalar(p)}
    valid = sorted(sel_by_lig.keys())

    n_pool = max(int(round(len(valid) * pool_frac)), 1) if valid else 0
    ranked = sorted(valid, key=lambda l: sel_by_lig[l]["scalar"])
    pool_ids = ranked[:n_pool]

    pool_dir = Path(root) / "pool" / f"pocket_{pid:03d}"
    pool_dir.mkdir(parents=True, exist_ok=True)
    mols_r1 = _read_sdf_mols(r1_dir / "mols.sdf")
    _write_subset(mols_r1, pool_ids, pool_dir / "pool.sdf")

    n_control = min(num_final, len(valid))
    control_ids = sorted(rng.choice(np.array(valid, dtype=object),
                                    size=n_control, replace=False).tolist())
    control_dir = pocket_dir(root, "control", pid)
    control_dir.mkdir(parents=True, exist_ok=True)
    _write_subset(mols_r1, control_ids, control_dir / "mols.sdf")

    entry = {
        "pocket_id": pid,
        "n_r1_valid_sdf": len(r1_info["ligand_ids"]),
        "n_r1_panel_valid": len(valid),
        "n_pool": len(pool_ids),
        "pool_ids": pool_ids,
        "pool_sel_scalar": {l: sel_by_lig[l]["scalar"] for l in pool_ids},
        "control_ids": control_ids,
        "n_r2_valid_sdf": len(r2_info["ligand_ids"]),
        "guided_mode": "pool_similarity_rerank",
    }

    mols_r2 = _read_sdf_mols(r2_dir / "mols.sdf")
    if not pool_ids or not r2_info["ligand_ids"]:
        fallback = list(r2_info["ligand_ids"])
        rng.shuffle(fallback)
        guided_ids = sorted(fallback[:num_final])
        entry["guided_mode"] = "random_fallback_no_pool"
    else:
        pool_fps = {l: _ecfp_bits(mols_r1[l]) for l in pool_ids if l in mols_r1}
        pool_ids_f = [l for l in pool_ids if l in pool_fps]
        scalars = np.array([sel_by_lig[l]["scalar"] for l in pool_ids_f])
        order = np.argsort(scalars)
        ranks = np.empty(len(pool_ids_f))
        ranks[order] = np.arange(len(pool_ids_f))
        adv = (len(pool_ids_f) - ranks) / max(len(pool_ids_f), 1)
        adv_w = {pool_ids_f[i]: float(adv[i]) for i in range(len(pool_ids_f))}
        denom = sum(adv_w.values()) or 1.0
        scored = []
        for lig in r2_info["ligand_ids"]:
            mol = mols_r2.get(lig)
            if mol is None:
                continue
            fp = _ecfp_bits(mol)
            score = sum(w * _tanimoto(fp, pool_fps[j])
                        for j, w in adv_w.items()) / denom
            scored.append((score, lig))
        scored.sort(key=lambda x: (-x[0], x[1]))
        guided_ids = [lig for _, lig in scored[:num_final]]
        entry["guided_scores"] = {lig: float(s) for s, lig in scored[:num_final]}
    entry["guided_ids"] = guided_ids
    guided_dir = pocket_dir(root, "guided", pid)
    guided_dir.mkdir(parents=True, exist_ok=True)
    _write_subset(mols_r2, guided_ids, guided_dir / "mols.sdf")
    return entry


def cmd_select(args):
    params, calib_src = load_calib(args.root)
    pockets = _parse_pockets(args.pockets)
    rng = np.random.default_rng(args.rng_seed)
    manifest = {"calib": calib_src, "num_final": args.num_final,
                "pool_frac": args.pool_frac, "rng_seed": args.rng_seed,
                "entries": []}
    for pid in pockets:
        entry = select_pocket(args.root, pid, params, args.num_final,
                              args.pool_frac, rng)
        manifest["entries"].append(entry)
        print(f"[select] p{pid:03d}: pool={entry['n_pool']} "
              f"control={len(entry['control_ids'])} "
              f"guided={len(entry['guided_ids'])} "
              f"(mode={entry['guided_mode']})", flush=True)
    out = Path(args.root) / "selection_manifest.json"
    _merge_manifest(out, manifest)
    print(f"[select] manifest (merged) -> {out}", flush=True)


# ======================================================================
# run-shard —— 单作业编排：GPU 采样与 CPU 面板对接流水线复用
# ====================================================================

def cmd_run_shard(args):
    _bootstrap_pkg_path()
    from fgfr2_model import ensure_vendor_on_path
    ensure_vendor_on_path()

    root = args.root
    pockets = _parse_pockets(args.pockets)
    dock_py = os.environ.get("DOCK_PY", DEFAULT_DOCK_PY)
    if not os.path.exists(dock_py):
        print(f"[run-shard] DOCK_PY missing: {dock_py}", flush=True)
        return 1
    tmpdir = os.path.join("/dev/shm", f"armB_{os.getpid()}")
    this_file = os.path.abspath(__file__)
    logs_dir = os.path.join(root, "dock", "logs")
    os.makedirs(logs_dir, exist_ok=True)
    n_workers = args.workers

    def spawn(group, pid):
        procs = []
        for k in range(n_workers):
            logf = open(os.path.join(
                logs_dir, f"{group}_p{pid:03d}_s{k}.log"), "a")
            cmd = [dock_py, this_file, "dock-panel", "--group", group,
                   "--pocket", str(pid), "--slice", str(k),
                   "--nslices", str(n_workers),
                   "--receptors", "FGFR1,FGFR2,FGFR3,FGFR4",
                   "--root", root, "--tmpdir", tmpdir,
                   "--exhaustiveness", str(args.exhaustiveness),
                   "--n-poses", str(args.n_poses),
                   "--vina-cpu", str(args.vina_cpu)]
            procs.append(subprocess.Popen(cmd, stdout=logf, stderr=logf))
        return procs

    st = {pid: {"stage": "PENDING", "procs": []} for pid in pockets}

    def live_procs():
        return sum(len(s["procs"]) for s in st.values())

    def reap():
        for s in st.values():
            if s["procs"]:
                s["procs"] = [p for p in s["procs"] if p.poll() is None]

    sampler = _Sampler(args.ckpt, args.device)
    params, calib_src = load_calib(root)
    rng = np.random.default_rng(args.rng_seed)
    manifest = {"calib": calib_src, "num_final": args.num_final,
                "pool_frac": args.pool_frac, "rng_seed": args.rng_seed,
                "shard": args.shard_name, "entries": []}

    def write_manifest():
        _merge_manifest(Path(root) / f"selection_manifest_{args.shard_name}.json",
                        manifest)

    def next_ready_spawns():
        prio = []
        for pid in pockets:
            s = st[pid]
            if s["stage"] == "WAIT_R1":
                prio.append((0, pid, "R1A"))
            elif s["stage"] == "R1A":
                prio.append((1, pid, "R1B"))
            elif s["stage"] == "SEL":
                prio.append((2, pid, "GA"))
            elif s["stage"] == "GA":
                prio.append((3, pid, "GB"))
        prio.sort()
        return [(pid, nxt) for _, pid, nxt in prio]

    def fill_slots():
        reap()
        for pid, nxt in next_ready_spawns():
            if live_procs() + n_workers > args.max_procs:
                break
            group = "r1" if nxt in ("R1A", "R1B") else "guided"
            st[pid]["procs"] += spawn(group, pid)
            st[pid]["stage"] = nxt
            print(f"[run-shard] p{pid:03d} -> {nxt} "
                  f"(live={live_procs()})", flush=True)

    def promote():
        reap()
        for pid in pockets:
            s = st[pid]
            if s["procs"]:
                continue
            if s["stage"] == "R1B":
                entry = select_pocket(root, pid, params, args.num_final,
                                      args.pool_frac, rng)
                manifest["entries"].append(entry)
                write_manifest()
                s["stage"] = "SEL"
                print(f"[run-shard] select p{pid:03d}: guided="
                      f"{len(entry['guided_ids'])} control="
                      f"{len(entry['control_ids'])} "
                      f"(mode={entry['guided_mode']})", flush=True)
            elif s["stage"] == "GB":
                s["stage"] = "DONE"
                print(f"[run-shard] p{pid:03d} DONE", flush=True)

    t_start = time.time()
    for pid in pockets:
        info1 = sampler.sample_pocket(1, pid, args.num_mols, root,
                                      args.seed * 1000 + pid,
                                      batch_size=args.batch_size)
        print(f"[run-shard] r1 p{pid:03d} sampled {info1['n_valid']} "
              f"(frag {info1['n_frag_filtered']}, bs {info1.get('batch_size')}, "
              f"{time.time() - t_start:.0f}s)", flush=True)
        st[pid]["stage"] = "WAIT_R1"
        fill_slots()
        promote()
        info2 = sampler.sample_pocket(2, pid, args.num_mols, root,
                                      (args.seed + 1000) * 1000 + pid,
                                      batch_size=args.batch_size)
        print(f"[run-shard] r2 p{pid:03d} sampled {info2['n_valid']} "
              f"(frag {info2['n_frag_filtered']}, bs {info2.get('batch_size')}, "
              f"{time.time() - t_start:.0f}s)", flush=True)
        fill_slots()
        promote()

    while any(st[p]["stage"] != "DONE" for p in pockets):
        promote()
        fill_slots()
        time.sleep(15)

    for pid in pockets:
        marker = pocket_dir(root, "guided", pid) / "dock_done.json"
        with open(marker, "w") as f:
            json.dump({"pocket_id": pid, "ts": time.time()}, f)
    done_path = Path(root) / f"shard_done_{args.shard_name}.json"
    with open(done_path, "w") as f:
        json.dump({"pockets": pockets, "num_mols": args.num_mols,
                   "num_final": args.num_final,
                   "exhaustiveness": args.exhaustiveness,
                   "elapsed_s": time.time() - t_start, "ts": time.time()},
                  f, indent=1)
    print(f"[run-shard] SHARD_DONE {args.shard_name} "
          f"({time.time() - t_start:.0f}s) -> {done_path}", flush=True)
    return 0


# ======================================================================
# summarize —— 面板汇总 + Sel_norm 对比 + 显著性
# ====================================================================

def _load_selection_manifests(root):
    entries = {}
    for path in sorted(glob.glob(os.path.join(root, "selection_manifest*.json"))):
        with open(path) as f:
            m = json.load(f)
        for e in m.get("entries", []):
            entries[e["pocket_id"]] = e
    return entries


def _write_merged_panel(out_path, rows):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ligand", "receptor", "minimize"])
        for lig in sorted(rows):
            for rec in FAMILIES:
                v = rows[lig].get(rec)
                w.writerow([lig, rec, "" if v is None else "%.3f" % v])


def _group_stats(rows, params):
    per_lig = {}
    for lig, sc in rows.items():
        p = sel_norm_panel(sc, params)
        if p is None:
            continue
        per_lig[lig] = {"panel": p, "scalar": sel_scalar(p),
                        "pocket": pocket_of(lig)}
    return per_lig


def cmd_summarize(args):
    root = args.root
    params, calib_src = load_calib(root)
    sel_entries = _load_selection_manifests(root)
    control_ids = {pid: set(e["control_ids"]) for pid, e in sel_entries.items()}

    panels = {"r1": _load_panel_rows(root, "r1"),
              "guided": _load_panel_rows(root, "guided")}
    panels["control"] = {lig: sc for lig, sc in panels["r1"].items()
                         if lig in control_ids.get(pocket_of(lig), set())}

    per = {g: _group_stats(panels[g], params) for g in ("guided", "control")}
    stats = {}
    for group in ("guided", "control"):
        pl = per[group]
        scalars = np.array([v["scalar"] for v in pl.values()])
        pocket_means = {}
        for pid in sorted({v["pocket"] for v in pl.values()}):
            pocket_means[pid] = float(np.mean(
                [v["scalar"] for v in pl.values() if v["pocket"] == pid]))
        iso = {}
        for X in OFF_TARGETS:
            vals = np.array([v["panel"][X] for v in pl.values()])
            iso[X] = {"mean": float(vals.mean()), "std": float(vals.std()),
                      "n": int(len(vals))}
        stats[group] = {
            "n_mols_panel_complete": int(len(pl)),
            "n_pockets": len(pocket_means),
            "sel_scalar_mean": float(scalars.mean()),
            "sel_scalar_std": float(scalars.std()),
            "sel_scalar_median": float(np.median(scalars)),
            "sel_scalar_p10": float(np.percentile(scalars, 10)),
            "per_isoform": iso,
            "pocket_mean_scalar": pocket_means,
        }

    g_pm = stats["guided"]["pocket_mean_scalar"]
    c_pm = stats["control"]["pocket_mean_scalar"]
    common = sorted(set(g_pm) & set(c_pm))
    rng = np.random.default_rng(args.rng_seed)
    test_out = {"n_pocket_pairs": len(common)}

    d = np.array([g_pm[p] - c_pm[p] for p in common])
    test_out["scalar_pocket_paired"] = {
        "diff_mean": float(d.mean()),
        "diff_std": float(d.std()),
        "cohen_d_paired": float(d.mean() / (d.std() or 1.0)),
        "p_signflip_perm": permutation_test_paired(d, args.n_perm, rng),
    }
    for X in OFF_TARGETS:
        gd = np.array([v["panel"][X] for v in per["guided"].values()])
        cd = np.array([v["panel"][X] for v in per["control"].values()])
        g_pk = np.array([np.mean([v["panel"][X] for v in per["guided"].values()
                                  if v["pocket"] == p]) for p in common])
        c_pk = np.array([np.mean([v["panel"][X] for v in per["control"].values()
                                  if v["pocket"] == p]) for p in common])
        dd = g_pk - c_pk
        _, p_mw = mann_whitney_u(gd, cd)
        test_out[X] = {
            "guided_mean": float(gd.mean()), "control_mean": float(cd.mean()),
            "diff_molecule_mean": float(gd.mean() - cd.mean()),
            "diff_pocket_mean": float(dd.mean()),
            "p_signflip_perm_pocket": permutation_test_paired(dd, args.n_perm, rng),
            "p_mannwhitney_molecule": float(p_mw),
        }

    n_gen, n_val = {}, {}
    for tag in ("r1", "r2"):
        n_gen[tag] = n_val[tag] = 0
        for dpath in glob.glob(os.path.join(root, GROUP_DIR[tag], "pocket_*",
                                            "done.json")):
            with open(dpath) as f:
                info = json.load(f)
            n_gen[tag] += info["n_generated"]
            n_val[tag] += info["n_valid"]
    n_guided = sum(len(e.get("guided_ids", [])) for e in sel_entries.values())
    n_control = sum(len(e.get("control_ids", [])) for e in sel_entries.values())

    summary = {
        "arm": "B (sampling-side guidance, two-round selection)",
        "ckpt": args.ckpt,
        "calib": calib_src,
        "protocol": {
            "score_col": "minimize",
            "exhaustiveness": args.exhaustiveness,
            "note": ("global dock ex=%d -> best pose -> score -> optimize; "
                     "mu/sigma calibrated at ex=8 (deviation recorded)" %
                     args.exhaustiveness),
            "sel_norm_def": ("z_FGFR2 - z_X, X in {FGFR1,FGFR3,FGFR4}; "
                             "z=(minimize-mu)/sigma; scalar=mean over X; "
                             "lower = more FGFR2-selective"),
        },
        "sampling": {
            "seed_r1": args.seed_r1, "seed_r2": args.seed_r1 + 1000,
            "n_generated": n_gen, "n_valid": n_val,
            "validity_rate": {k: (n_val[k] / n_gen[k]) if n_gen[k] else None
                              for k in n_gen},
            "n_guided_delivered": n_guided, "n_control_delivered": n_control,
        },
        "groups": stats,
        "tests": test_out,
        "deviations": [
            "round-2 = pool-similarity rerank (selection-style guidance), not "
            "reverse-process conditioning",
            "panel exhaustiveness 4 (calib/sanity protocol = 8); same protocol "
            "for both arms -> paired comparison internally valid",
            "single sampling seed pair (r1/r2) - first-batch preview; 3-seed "
            "expansion pending",
            "environment incident (resolved): pyg_lib/torch_cluster installed "
            "into targetdiff env on 08-28 silently changed knn_graph semantics "
            "(loop=False) vs the training/G2-era pure-torch fallback "
            "(loop=True), producing 100% fragmentary molecules; arm B "
            "restores G2-era semantics via vendor_shadow_armB (pure fallback "
            "forced; vendor tree and shared env untouched); post-fix validity "
            "~95% matches G2",
        ],
    }
    with open(Path(root) / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    _write_merged_panel(Path(root) / "panel_r1.csv", panels["r1"])
    _write_merged_panel(Path(root) / "panel_guided.csv", panels["guided"])
    _write_merged_panel(Path(root) / "panel_control.csv", panels["control"])

    sp = test_out["scalar_pocket_paired"]
    lines = ["# armB summary preview", "",
             "- guided n=%d (pockets %d), control n=%d (pockets %d)" %
             (stats["guided"]["n_mols_panel_complete"], stats["guided"]["n_pockets"],
              stats["control"]["n_mols_panel_complete"], stats["control"]["n_pockets"]),
             "- Sel_scalar mean: guided=%.4f control=%.4f diff=%+.4f (pocket-paired p=%.5f)" %
             (stats["guided"]["sel_scalar_mean"], stats["control"]["sel_scalar_mean"],
              sp["diff_mean"], sp["p_signflip_perm"]),
             ""]
    for X in OFF_TARGETS:
        t = test_out[X]
        lines.append("- %s: guided %.4f vs control %.4f diff %+.4f "
                     "(p_pocket=%.5f, p_MW=%.5f)" %
                     (X, t["guided_mean"], t["control_mean"],
                      t["diff_molecule_mean"], t["p_signflip_perm_pocket"],
                      t["p_mannwhitney_molecule"]))
    with open(Path(root) / "preview.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"[summarize] -> {Path(root) / 'summary.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="P2 arm B: guided sampling driver")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample")
    s.add_argument("--round", type=int, choices=[1, 2], required=True)
    s.add_argument("--pockets", required=True)
    s.add_argument("--num-mols", type=int, default=100)
    s.add_argument("--batch-size", type=int, default=50,
                   help="sampling batch; auto-halved on CUDA OOM (min 5)")
    s.add_argument("--seed", type=int, default=2021)
    s.add_argument("--ckpt", default=os.environ.get("ARM_B_CKPT", DEFAULT_CKPT))
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--root", default=DEFAULT_ROOT)
    s.set_defaults(func=cmd_sample)

    d = sub.add_parser("dock-panel")
    d.add_argument("--group", required=True, choices=list(GROUP_DIR))
    d.add_argument("--pocket", type=int, required=True)
    d.add_argument("--slice", type=int, default=0)
    d.add_argument("--nslices", type=int, default=1)
    d.add_argument("--receptors", default="FGFR1,FGFR2,FGFR3,FGFR4")
    d.add_argument("--exhaustiveness", type=int, default=4)
    d.add_argument("--n-poses", type=int, default=5)
    d.add_argument("--vina-cpu", type=int, default=1)
    d.add_argument("--root", default=DEFAULT_ROOT)
    d.add_argument("--tmpdir", default="/dev/shm/armB")
    d.set_defaults(func=cmd_dock_panel)

    g = sub.add_parser("select")
    g.add_argument("--pockets", required=True)
    g.add_argument("--num-final", type=int, default=50)
    g.add_argument("--pool-frac", type=float, default=0.5)
    g.add_argument("--rng-seed", type=int, default=2021)
    g.add_argument("--root", default=DEFAULT_ROOT)
    g.set_defaults(func=cmd_select)

    r = sub.add_parser("run-shard")
    r.add_argument("--pockets", required=True)
    r.add_argument("--num-mols", type=int, default=100)
    r.add_argument("--batch-size", type=int, default=50,
                   help="sampling batch; auto-halved on CUDA OOM (min 5)")
    r.add_argument("--num-final", type=int, default=50)
    r.add_argument("--pool-frac", type=float, default=0.5)
    r.add_argument("--seed", type=int, default=2021)
    r.add_argument("--rng-seed", type=int, default=2021)
    r.add_argument("--ckpt", default=os.environ.get("ARM_B_CKPT", DEFAULT_CKPT))
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--root", default=DEFAULT_ROOT)
    r.add_argument("--workers", type=int, default=5)
    r.add_argument("--max-procs", type=int, default=5)
    r.add_argument("--exhaustiveness", type=int, default=4)
    r.add_argument("--n-poses", type=int, default=5)
    r.add_argument("--vina-cpu", type=int, default=1)
    r.add_argument("--shard-name", default="s0")
    r.set_defaults(func=cmd_run_shard)

    m = sub.add_parser("summarize")
    m.add_argument("--root", default=DEFAULT_ROOT)
    m.add_argument("--ckpt", default=os.environ.get("ARM_B_CKPT", DEFAULT_CKPT))
    m.add_argument("--n-perm", type=int, default=10000)
    m.add_argument("--rng-seed", type=int, default=2021)
    m.add_argument("--exhaustiveness", type=int, default=4)
    m.add_argument("--seed-r1", type=int, default=2021)
    m.set_defaults(func=cmd_summarize)

    args = ap.parse_args()
    rc = args.func(args)
    sys.exit(rc if rc is not None else 0)


if __name__ == "__main__":
    main()
