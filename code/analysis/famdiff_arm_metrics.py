# -*- coding: utf-8 -*-
"""FamDiff 各臂质量指标统一补算（v1/v2/v3 sanity_gen 归档 + armC 面板分聚合）。
口径与 B1/基线对齐：
- 分子性质（QED/SA Ertl/validity/uniqueness/diversity）：eval_helpers/metrics.py
- 对接（面板协议）：dock/{arm}_{rec}.csv 的 minimize 列，有效行 -15<=s<0，分子均值
- 输出：data/gen_archive/arm_metrics_summary.json
"""
import sys, os, glob, json, csv, statistics, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_helpers"))
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from metrics import summarize_smiles

ROOT = Path(__file__).resolve().parents[2] / "data" / "gen_archive"

OUT = os.path.join(ROOT, "arm_metrics_summary.json")

def arm_quality(base, arms=("normal", "permuted")):
    """对 sanity_gen* 结构（base/{arm}/pocket_*/mols.sdf）算分子性质。"""
    res = {}
    for arm in arms:
        pdir = os.path.join(base, arm)
        if not os.path.isdir(pdir):
            continue
        smis = []
        for pk in sorted(glob.glob(os.path.join(pdir, "pocket_*"))):
            mols = [m for m in Chem.SDMolSupplier(os.path.join(pk, "mols.sdf"),
                                                   sanitize=True, removeHs=False)]
            smis += [Chem.MolToSmiles(m) for m in mols if m is not None]
        if smis:
            r = summarize_smiles(smis)
            res[arm] = {k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items() if not k.startswith("n_")}
            res[arm]["n_molecules"] = len(smis)
    return res

def arm_dock(base, arms=("normal", "permuted")):
    """对 dock/{arm}_{rec}.csv 聚合四受体分子均值（minimize 列）。"""
    res = {}
    for arm in arms:
        per_rec = {}
        for rec in ("FGFR1", "FGFR2", "FGFR3", "FGFR4"):
            p = os.path.join(base, "dock", f"{arm}_{rec}.csv")
            if not os.path.exists(p):
                continue
            vals = []
            for r in csv.DictReader(open(p)):
                try:
                    s = float(r["minimize"])
                except (ValueError, TypeError):
                    continue
                if -15 <= s < 0:
                    vals.append(s)
            if vals:
                per_rec[rec] = round(statistics.mean(vals), 3)
                per_rec[rec + "_n"] = len(vals)
        if per_rec:
            res[arm] = per_rec
    return res

summary = {"_comment": "面板协议=Vina ex=4 minimize 列；QED/SA=metrics.py（Ertl）；生成口径见 data_famdiff_bench.json"}
for name, d in [("famdiff_add_v1", "sanity_gen"),
                ("famdiff_film_v2", "sanity_gen_v2"),
                ("famdiff_ctx_v3", "sanity_gen_v3")]:
    base = os.path.join(ROOT, d)
    if os.path.isdir(base):
        summary[name] = {"quality": arm_quality(base), "dock": arm_dock(base)}
        print(name, "done:", summary[name]["dock"].get("normal"))

json.dump(summary, open(OUT, "w"), indent=1)
print("saved", OUT)
