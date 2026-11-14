import json
import math

MAIN = "data/g5/probe_results/results.json"
VD = "data/g5/probe_results/verdict_draft.json"

def walk(o, path, hits):
    if isinstance(o, float) and not math.isfinite(o):
        hits.append(path)
    elif isinstance(o, dict):
        for k, v in o.items():
            walk(v, path + "." + str(k), hits)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, path + "[%d]" % i, hits)

j = json.load(open(MAIN, encoding="utf-8"))
v = json.load(open(VD, encoding="utf-8"))
hits = []
walk(j, "results", hits)
print("NaN_HITS:", hits[:10], "count=", len(hits))
print("VERDICT_OVERALL:", v["overall"])
for m in ("logistic", "mlp"):
    vm = v["per_model"][m]
    print("VERDICT", m, vm["verdict"], vm["rule"], vm["criteria_block"], vm["inputs"])
for task in ("T1p", "T2pb", "T3pb", "T4"):
    for m in ("logistic", "mlp"):
        s = j["tasks"][task][m]
        print("TASK", task, m,
              "acc=%.4f" % s["acc_mean"], "std=%.4f" % s["acc_std"],
              "CI=[%.4f,%.4f]" % (s["ci_low_mean"], s["ci_high_mean"]),
              "per_seed=", [(r["seed"], round(r["acc"], 4),
                             round(r["ci_low"], 4), round(r["ci_high"], 4))
                            for r in s["per_seed"]])
for m in ("logistic", "mlp"):
    d = j["delta"][m]
    print("DELTA", m, "mean=%.4f" % d["delta_mean"],
          "CI=[%.4f,%.4f]" % (d["ci_low_mean"], d["ci_high_mean"]))
    d4 = (j.get("delta_t4") or {}).get(m)
    if d4:
        print("DELTA_T4", m, "mean=%.4f" % d4["delta_mean"],
              "CI=[%.4f,%.4f]" % (d4["ci_low_mean"], d4["ci_high_mean"]))
print("MIN_SUPPORT:", j["min_test_support_pockets"])
print("EXCL_T2PB:", (j.get("exclusions") or {}).get("T2pb"))
print("EXCL_T1P:", (j.get("exclusions") or {}).get("T1p"))
print("D4:", j.get("d4_pairwise_supplement"))
print("RECALLS_T2PB:")
for m in ("logistic", "mlp"):
    for r in j["tasks"]["T2pb"][m]["per_seed"]:
        print(" ", m, r["seed"], {k: (round(x, 4) if x is not None else None)
              for k, x in r["recalls_test"].items()})
print("RECALLS_T3PB:")
for m in ("logistic", "mlp"):
    for r in j["tasks"]["T3pb"][m]["per_seed"]:
        print(" ", m, r["seed"], {k: (round(x, 4) if x is not None else None)
              for k, x in r["recalls_test"].items()})
print("RECALLS_T1P:")
for m in ("logistic", "mlp"):
    for r in j["tasks"]["T1p"][m]["per_seed"]:
        print(" ", m, r["seed"], {k: (round(x, 4) if x is not None else None)
              for k, x in r["recalls_test"].items()})
print("RECALLS_T4:")
for m in ("logistic", "mlp"):
    for r in j["tasks"]["T4"][m]["per_seed"]:
        print(" ", m, r["seed"], {k: (round(x, 4) if x is not None else None)
              for k, x in r["recalls_test"].items()})
