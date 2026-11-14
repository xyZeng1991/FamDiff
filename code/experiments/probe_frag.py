#!/usr/bin/env python3
"""Post-sampling fragment-rate probe.
Usage: python probe_frag.py <root> <group=r1|r2> [threshold=0.5]
Reads done.json (n_generated / n_valid / n_frag_filtered), exits 1 if the
fragment rate exceeds threshold or if no done.json is found at all."""
import glob
import json
import os
import sys

root, group = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "r1"
group = {"r1": "round1", "r2": "round2",
         "guided": "guided", "control": "control"}.get(group, group)
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5

tot = valid = frag = fail = 0
files = sorted(glob.glob(os.path.join(root, group, "*", "done.json")))
for f in files:
    d = json.load(open(f))
    tot += d.get("n_generated", 0)
    valid += d.get("n_valid", 0)
    frag += d.get("n_frag_filtered", 0)
    fail += d.get("n_recon_fail", 0)

if tot == 0:
    print("PROBE_%s NO_DATA (no done.json under %s/%s)" % (group.upper(), root, group))
    sys.exit(1)
rate = frag / tot
verdict = "OK" if rate <= thr else "ALARM"
print("PROBE_%s pockets=%d total=%d valid=%d frag=%d recon_fail=%d "
      "frag_rate=%.3f threshold=%.2f -> %s"
      % (group.upper(), len(files), tot, valid, frag, fail, rate, thr, verdict))
sys.exit(0 if rate <= thr else 1)
