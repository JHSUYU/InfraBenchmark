"""Estimate (on a recording WITHOUT the change) how many fc answers would change if the first bucket buffer of
every backward pass stayed taken until the end of that pass (a local of backward() holding it). usage: RUN"""
import collections, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tracer"))
from pool_z3 import belief_labels  # noqa: E402

run = sys.argv[1]
tdir = os.path.join(run, "bug_traced", "trace")
tot = collections.Counter()
for rank in range(4):
    recs = json.load(open(os.path.join(tdir, f"rank{rank}.trace.json")))["records"]
    ops = [r for r in recs if r["type"] == "op"]
    by_seq = {r["seq"]: r for r in ops}

    def extra(seq, ctx):
        ev, pair, aod, t0 = ctx["ev"], ctx["pair"], ctx["alloc_of_done"], ctx["t0"]
        fw = ctx["fw"]
        # buffers written on the reduce stream, by step of their first write
        first = {}
        for i in seq:
            if ev[i]["action"] == "alloc" and ctx["is_buf"].get(i) and fw.get(i) is not None:
                st = fw[i].get("step")
                if st is not None and st not in first:
                    first[st] = i
        # end of backward of step s: the last reduce-stream copy of that step
        last_copy = {}
        for r in ops:
            if r["name"] == "aten::copy_" and r.get("step") is not None and r["stream"] == fw[first[0]]["stream"]:
                last_copy[r["step"]] = max(last_copy.get(r["step"], 0), r["t_submit_us"])
        out = list(seq)
        for st, b in first.items():
            done = pair.get(b, {}).get("done")
            if done is None or st not in last_copy:
                continue
            tend = last_copy[st] + t0
            k = max(n for n, i in enumerate(out) if ev[i]["time_us"] <= tend)
            if out.index(done) < k:
                out.remove(done)
                out.insert(k, done)
        return {"hold_first": out}

    lab = belief_labels(tdir, rank, recs, (0.0,), extra_orders=extra)[0]
    n = sum(lab["hold_first"][k][0.0] != lab["real"][k][0.0] for k in lab["real"])
    print(f"rank {rank}: answers that change: {n} of {len(lab['real'])}")
