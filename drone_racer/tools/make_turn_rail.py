#!/usr/bin/env python3
"""Cut a full-race rail down to the G0 turnaround stage: only samples whose target is G0 lower,
S0, G0 upper or G1, in both laps. Stage 1 of the curriculum trains the maneuver every run has
died at (E55 / queue 6: S0 passed in 0.9% of episodes, G0 upper in 0%)."""
import json, sys
import numpy as np
src, dst = sys.argv[1], sys.argv[2]
keep_ids = {"G0", "S0", "G0-upper", "G1"}
r = json.load(open(src)); seq = r["meta"]["sequence"]
keep = sorted({t for t, gid in enumerate(seq) if gid in keep_ids and t > 0})
ng = np.array(r["next_gate"]); m = np.isin(ng, keep)
out = {k: (np.array(v)[m].tolist() if k in ("tau", "p_enu", "v_enu", "yaw", "quat_wxyz", "omega_flu", "next_gate") else v)
       for k, v in r.items()}
out["pad_idx"] = [0]                      # unused: the stage runs with rail_start_pad_frac 0
out["meta"] = dict(r["meta"], stage="G0 turnaround only", targets=keep)
json.dump(out, open(dst, "w"))
print(f"wrote {dst}: {int(m.sum())} of {len(ng)} samples, targets {keep}")
