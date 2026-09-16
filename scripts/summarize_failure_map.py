"""Where did the pilot's drones end? Reads eval_pilot.py --failure_map JSON (records)."""
import collections
import json
import sys

for path in sys.argv[1:]:
    m = json.load(open(path))
    rec = m["records"]
    print(f"== {path.split('/')[-1]}: {len(rec)} records, num_gates {m['num_gates']}")
    if rec:
        print("  first record:", json.dumps(rec[0])[:400])
    keys = rec[0].keys() if rec else []
    tk = next((k for k in ("target", "target_gate", "gate", "next_gate") if k in keys), None)
    rk = next((k for k in ("term", "reason", "termination", "cause") if k in keys), None)
    te = next((k for k in ("t", "t_end", "time", "time_s") if k in keys), None)
    if tk:
        print("  by target/term:", collections.Counter((r.get(tk), r.get(rk)) for r in rec).most_common(10))
    if te:
        print("  end times:", sorted(round(float(r[te]), 1) for r in rec))
