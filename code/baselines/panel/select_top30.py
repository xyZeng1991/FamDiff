#!/usr/bin/env python
# deploy/select_top30.py -- G4 step: rank armC pool molecules (3 seeds, complete
# gated 4-receptor panels) by mean-form and max-form Sel scalar; report top-30
# under each and the overlap (decision evidence for metric-form unification).
# Output: data/armC_top30.csv (all molecules w/ both scalars+ranks, top-30 flagged)
import csv
import glob
import json
import os

import numpy as np

RUN = "/data/home/$USER/run"
BASE = os.path.join(RUN, "data/baseline_sel")
FAMILIES = ("FGFR1", "FGFR2", "FGFR3", "FGFR4")
OFF = ("FGFR1", "FGFR3", "FGFR4")
MIN_HEAVY = 8


def load_params():
    with open(os.path.join(RUN, "data/armB_gen/calib/calib_result.json")) as f:
        return json.load(f)["params"]


def load_validity(seed):
    p = os.path.join(BASE, "validity", "armC_%s_heavy.json" % seed)
    with open(p) as f:
        return json.load(f)["ligands"]


def load_rows(seed, col):
    rows = {}
    if seed == "s2021":
        srcs = [os.path.join(RUN, "data/armB_gen_v2/panel_r1.csv")]
    else:
        srcs = sorted(glob.glob(os.path.join(
            RUN, "data/armC_sel_%s/dock/parts/*.csv" % seed[1:])))
    for p in srcs:
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                rec = (row.get("receptor") or "").strip().upper()
                if rec not in FAMILIES:
                    continue
                try:
                    sc = float(row[col])
                except (KeyError, TypeError, ValueError):
                    continue
                if not np.isfinite(sc):
                    continue
                rows.setdefault(row["ligand"], {})[rec] = sc
    return rows


def main():
    params = load_params()
    mols = []
    for seed in ("s2021", "s2022", "s2023"):
        rows = load_rows(seed, "minimize")
        heavy = load_validity(seed)
        n = 0
        for lig, s in rows.items():
            if any(F not in s for F in FAMILIES):
                continue
            nh = heavy.get(lig)
            if nh is None or nh < MIN_HEAVY:
                continue
            z = {F: (s[F] - params[F]["mu"]) / params[F]["sigma"] for F in FAMILIES}
            mean_v = float(np.mean([z["FGFR2"] - z[X] for X in OFF]))
            max_v = float(z["FGFR2"] - max(z[X] for X in OFF))
            mols.append({"ligand": lig, "seed": seed, "n_heavy": nh,
                         "scalar_mean": mean_v, "scalar_max": max_v})
            n += 1
        print("[top30] %s pool=%d" % (seed, n))

    for key, tag in (("scalar_mean", "rank_mean"), ("scalar_max", "rank_max")):
        order = sorted(range(len(mols)), key=lambda i: mols[i][key])
        for r, i in enumerate(order):
            mols[i][tag] = r + 1

    tm = set((m["ligand"], m["seed"]) for m in mols if m["rank_mean"] <= 30)
    tx = set((m["ligand"], m["seed"]) for m in mols if m["rank_max"] <= 30)
    print("[top30] total=%d | top30 mean=%d top30 max=%d overlap=%d"
          % (len(mols), len(tm), len(tx), len(tm & tx)))
    print("[top30] in mean-top30 not max-top30: %d" % len(tm - tx))
    for k in sorted(tm - tx)[:8]:
        m = next(m for m in mols if (m["ligand"], m["seed"]) == k)
        print("   %s %s mean_rank=%d max_rank=%d (mean=%.3f max=%.3f)"
              % (m["seed"], m["ligand"], m["rank_mean"], m["rank_max"],
                 m["scalar_mean"], m["scalar_max"]))
    print("[top30] top-5 by mean:", [(m["seed"], m["ligand"],
          round(m["scalar_mean"], 3), round(m["scalar_max"], 3))
          for m in sorted(mols, key=lambda x: x["rank_mean"])[:5]])
    print("[top30] top-5 by max: ", [(m["seed"], m["ligand"],
          round(m["scalar_mean"], 3), round(m["scalar_max"], 3))
          for m in sorted(mols, key=lambda x: x["rank_max"])[:5]])

    out = os.path.join(RUN, "data/armC_top30.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ligand", "seed", "n_heavy", "scalar_mean", "scalar_max",
                    "rank_mean", "rank_max", "top30_mean", "top30_max"])
        for m in sorted(mols, key=lambda x: x["rank_mean"]):
            w.writerow([m["ligand"], m["seed"], m["n_heavy"],
                        "%.4f" % m["scalar_mean"], "%.4f" % m["scalar_max"],
                        m["rank_mean"], m["rank_max"],
                        int(m["rank_mean"] <= 30), int(m["rank_max"] <= 30)])
    print("[top30] wrote", out)


if __name__ == "__main__":
    main()
