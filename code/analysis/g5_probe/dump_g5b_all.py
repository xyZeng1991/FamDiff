import json

BASE = "data/g5b"
for ck in ("2021", "2022", "2023"):
    j = json.load(open(BASE + "/probe_results_ckpt" + ck + "/results.json",
                     encoding="utf-8"))
    print("=== CKPT", ck, "===")
    for task in ("T1p", "T2pb", "T3pb"):
        for m in ("logistic", "mlp"):
            s = j["tasks"][task][m]
            print("TASK", task, m, "acc=%.4f" % s["acc_mean"], "std=%.4f" % s["acc_std"],
                  "CI=[%.4f,%.4f]" % (s["ci_low_mean"], s["ci_high_mean"]))
            for r in s["per_seed"]:
                print("   seed", r["seed"], "acc=%.4f" % r["acc"],
                      "CI=[%.4f,%.4f]" % (r["ci_low"], r["ci_high"]),
                      "recalls=", {k: (round(x, 4) if x is not None else None)
                                      for k, x in r["recalls_test"].items()})
