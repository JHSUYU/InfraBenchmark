"""Print, for one rank and step of a task 2 recording, every write into the buffers that hold saved attention views."""
import json, sys
d, rank, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
recs = json.load(open(f"{d}/rank{rank}.trace.json"))["records"]
stor = {r["range"][0] for r in recs if r["type"] == "saved" and r.get("step") == step and r["param"].endswith("in_proj_weight")}
print("storages of saved views:", stor)
for r in recs:
    if r.get("step") not in (step, step + 1): continue
    if r["type"] == "op" and any(w[0] in stor for w in r["writes"]) and r.get("op_param"):
        for w in r["writes"]:
            if w[0] in stor:
                ph = "fwd" if any("forward" in x for x in r["where"]) else "bwd"
                print(f'{r["step"]} {r["seq"]:6d} write  {r["op_param"]:30s} st {w[0]:4d} [{w[1]//4:6d},{(w[1]+w[2])//4:6d}) {ph} t={r["t_start_us"]/1e3:.1f}ms')
    if r["type"] in ("saved", "unsaved") and r["param"].endswith("in_proj_weight") and r.get("step") == step:
        w = r["range"]
        print(f'{r["step"]} {r["seq"]:6d} {r["type"]:7s} {r["param"]:30s} st {w[0]:4d} [{w[1]//4:6d},{(w[1]+w[2])//4:6d})')
