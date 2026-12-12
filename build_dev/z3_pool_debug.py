"""Debug: compare the simulated pool with the real buffers taken (internal records). usage: RUN RANK"""
import collections, json, sys
run, rank = sys.argv[1], int(sys.argv[2])
sys.argv = [sys.argv[0], run]
sys.path.insert(0, "build_dev"); sys.path.insert(0, "tracer")
import z3_pool_sim as S
recs = json.load(open(f"{run}/bug_traced/trace/rank{rank}.trace.json"))["records"]
try:
    acts, _ = S.prepare(recs)
except AssertionError as e:
    print("prepare failed:", str(e)[:300])
    bad = {s for s, _ in eval(str(e))}
    for r in recs:
        if r["seq"] in bad or any(r["seq"] - 3 <= s <= r["seq"] + 12 for s in list(bad)[:1]):
            print({k: r.get(k) for k in ("seq", "type", "name", "numel", "got", "op_param", "pool_param", "pool_range", "range", "step")},
                  [w for w in r.get("writes", [])][:3])
    sys.exit()
labels, _ = S.simulate(acts)
first_real = {}
bad = 0
for kind, seq, P, x in acts:
    if kind == "take":
        g = x["sim"][None]
        real = tuple(x["real_got"][:2]) if x["real_got"] else None
        if g in first_real and first_real[g] != real:
            bad += 1
            if bad < 6:
                print("take", seq, "step", x["step"], "numel", x["numel"], "sim buffer", g, "was", first_real[g], "real", real,
                      "looked", [(l["range"][:2], l["numel"], l["done"]) for l in x["looked"]])
        first_real.setdefault(g, real)
print("takes whose simulated buffer is not the real one:", bad)
