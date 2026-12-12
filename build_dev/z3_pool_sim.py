"""Task 2 v4 fairness study: rebuild the kept-buffer pool the way an agent can (timeline of the trace, sizes from the
model) and find the graded entries that hang on a pool answer the trace does not settle.

Each pool lookup (internal record pool_take) is placed between the visible host records just before and after it.
A kept buffer's event counts as clearly done when the GPU reached it >= GAP before the earlier record, clearly not
done when it reached it >= GAP after the later one; otherwise the answer is unclear. The simulation uses the real
answers (= the GPU reached the event before the moment of the lookup; checked against the logged answers), then,
for every unclear answer on its own, the other answer, and compares the read labels of the saved attention views.
usage: z3_pool_sim.py RUN [GAP_US]     -> RUN/bug_traced/pool_undecided.json"""
import collections, json, os, sys
sys.path.insert(0, "tracer")
import replay_z3
run = sys.argv[1]
GAP = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
numel = replay_z3.param_numels()
VISIBLE = ("op", "event_record", "event_wait", "sync_event", "sync_stream", "sync_device")
CH = 65536  # one third of an attention input projection


def prepare(recs):
    """-> list of actions in submission order, and the unclear answers"""
    front, done_at = collections.defaultdict(float), {}
    acts, pend_take, last_host = [], [], 0.0
    takes = []
    frees_at = collections.defaultdict(list)  # (region, offset) -> [(seq, param)]
    for r in recs:
        if r["type"] == "event_record" and "pool_param" in r:
            frees_at[tuple(r["pool_range"][:2])].append((r["seq"], r["pool_param"]))
    for r in recs:
        t = r["type"]
        if t in VISIBLE:
            host = r["t_submit_us"] if t == "op" else r["t_us"]
            for k in takes:
                if k["t_hi"] is None:
                    k["t_hi"] = host
            last_host = host
        if t == "op":
            front[r["stream"]] = max(front[r["stream"]], r["t_end_us"])
            P = r.get("op_param")
            if P is None and pend_take and r["name"] in ("aten::cat", "nccl::all_gather_into_tensor") and \
                    any("partition_parameters.py" in w or "comm.py" in w for w in r["where"]):
                # no parameter noted for this gather: the parameter that later releases this memory
                for k in pend_take:
                    w = next((w for w in r["writes"] if w[2] == 4 * k["numel"] and
                              (k["real_got"] is None or w[:2] == k["real_got"][:2])), None)
                    if w is not None:
                        P = next((q for sq, q in frees_at[tuple(w[:2])] if sq > r["seq"] and numel.get(q) == k["numel"]), None)
                        break
            if P in numel and r["name"] in ("aten::cat", "nccl::all_gather_into_tensor"):
                # (a buffer may start inside a memory region: the region also holds other buffers at other times)
                k = next((k for k in pend_take if k["numel"] == numel[P]), None)
                ws = [w for w in r["writes"] if w[2] == 4 * numel[P] and
                      (k is None or k["real_got"] is None or w[:2] == k["real_got"][:2])]
                if ws and k is not None:
                    pend_take.remove(k)
                    k["param"] = P
                    acts.append(("write", r["seq"], P, k))
        elif t == "event_wait" and r.get("event") in done_at:
            front[r["stream"]] = max(front[r["stream"]], done_at[r["event"]])
        elif t == "event_record":
            done_at[r["event"]] = front[r["stream"]]
            if "pool_param" in r:
                acts.append(("free", r["seq"], r["pool_param"], done_at[r["event"]]))
        elif t == "pool_take":
            k = {"seq": r["seq"], "numel": r["numel"], "t_look": r["t_us"], "t_lo": last_host, "t_hi": None,
                 "step": r["step"], "real_got": r["got"], "looked": r["looked"]}
            takes.append(k)
            pend_take.append(k)
            acts.append(("take", r["seq"], None, k))
        elif t in ("saved", "unsaved") and r["param"].endswith("attn.in_proj_weight") and r.get("range"):
            acts.append((t, r["seq"], r["param"], r))
    assert not pend_take, [(k["seq"], k["numel"]) for k in pend_take][:5]
    # logged answers agree with "the GPU reached the event before the lookup"
    for k in takes:
        for x in k["looked"]:
            assert (done_at[x["event"]] <= k["t_look"]) == x["done"], (k["seq"], x)
    return acts, done_at


def simulate(acts, flip=None, clear_each_step=False):
    """flip = (take seq, buffer id): answer the other way for that buffer at that lookup.
    -> {(step, 'blocks.k.attn.in_proj_weight#q'): label}, unclear answers met [(take seq, buffer id)]"""
    pool = []  # [buffer id, size, event done time]
    holder, size_of, nxt = {}, {}, [0]
    writes = collections.defaultdict(list)  # buffer -> [(seq, n, param)]
    views = {}  # saved tag -> (buffer, lo, hi, param, saved seq)
    pending_param = []
    cur = [0]
    unclear, labels = [], {}
    saved_groups = collections.defaultdict(list)
    for kind, seq, P, x in acts:
        if kind == "take":
            k, got = x, None
            if clear_each_step and k["step"] != cur[0]:
                cur[0] = k["step"]  # (a WRONG belief: the pool is emptied after every step)
                pool.clear()
            for i in range(len(pool) - 1, -1, -1):
                b, sz, c = pool[i]
                if sz < k["numel"]:
                    continue
                ans = c <= k["t_look"]
                if not (c + GAP <= k["t_lo"] or c - GAP >= k["t_hi"]):
                    unclear.append((k["seq"], b))
                    if flip == (k["seq"], b):
                        ans = not ans
                if ans:
                    got = b
                    del pool[i]
                    break
            if got is None:
                got = nxt[0]
                nxt[0] += 1
                size_of[got] = k["numel"]
            k.setdefault("sim", {})[flip] = got
            pending_param.append((k, got))
        elif kind == "write":
            k = x
            got = k["sim"][flip]
            holder[P] = got
            writes[got].append((seq, numel[P], P))
        elif kind == "free":
            b = holder.pop(P, None)
            if b is None:
                # gathered without the pool (the library's synchronous path for a parameter used outside its
                # module: a fresh buffer of the parameter's size), kept on release like any other
                b = nxt[0]
                nxt[0] += 1
                size_of[b] = numel[P]
            pool.append([b, size_of[b], x])
        elif kind == "saved":
            saved_groups[(x["step"], P)].append(x)
            g = saved_groups[(x["step"], P)]
            if len(g) % 3 == 0:
                trip = sorted(g[-3:], key=lambda r: r["range"][1])
                for c, r in enumerate(trip):
                    views[r["tag"]] = (holder[P], c * CH, (c + 1) * CH, P, r["seq"], "qkv"[c])
        elif kind == "unsaved" and x["tag"] in views:
            b, lo, hi, owner, sseq, c = views[x["tag"]]
            segs = [[lo, hi, owner]]
            for wseq, n, who in writes[b]:
                if sseq < wseq < seq and n > lo:
                    w1 = min(hi, n)
                    if who != owner and replay_z3.same_values(x["step"], who, lo, owner, lo, w1 - lo):
                        who = owner  # the same values
                    new = []
                    for s0, s1, o in segs:
                        if s1 <= lo or s0 >= w1:
                            new.append([s0, s1, o])
                            continue
                        if s0 < lo:
                            new.append([s0, lo, o])
                        new.append([max(s0, lo), min(s1, w1), who])
                        if s1 > w1:
                            new.append([w1, s1, o])
                    segs = new
            ok = all(o == owner for _, _, o in segs)
            key = (x["step"], owner + "#" + c)
            labels[key] = "wrong" if (not ok or labels.get(key) == "wrong") else "correct"
    return labels, unclear


def main():
    tdir = os.path.join(run, "bug_traced", "trace")
    world = len([f for f in os.listdir(tdir) if f.endswith(".trace.json")])
    names = replay_z3.model_names()
    base_rep = {r: replay_z3.replay_rank(json.load(open(f"{tdir}/rank{r}.trace.json"))["records"])[0] for r in range(world)}
    n_steps = max(s for r in base_rep for s in base_rep[r]) + 1
    und_local, und_applied = set(), set()
    alt_reads = collections.defaultdict(list)  # rank -> list of alternative {(step, key): label}
    cleared = {}  # rank -> {step: {key: label}} predicted by the WRONG belief "the pool is emptied after each step"
    for r in range(world):
        recs = json.load(open(f"{tdir}/rank{r}.trace.json"))["records"]
        acts, _ = prepare(recs)
        base, unclear = simulate(acts)
        cl, _ = simulate(acts, clear_each_step=True)
        cleared[r] = collections.defaultdict(dict)
        for (s, key), v in cl.items():
            cleared[r][s][key] = v
        print(f"rank {r}: reads that the belief 'emptied after each step' labels otherwise: "
              f"{sorted(k for k in base if cl.get(k) != base[k])}")
        real = {(s, p): e["label"] for s, d in base_rep[r].items() for p, e in d.items() if "#" in p}
        diff = [k for k in real if base.get(k) != real[k] and real[k] != "unknown"]
        print(f"rank {r}: simulated reads {len(base)}, differ from the replay {len(diff)} {diff[:4]}; unclear answers {len(set(unclear))}")
        changed_any = 0
        for f in sorted(set(unclear)):
            alt, _ = simulate(acts, f)
            ch = {k: v for k, v in alt.items() if base.get(k) != v}
            if ch:
                changed_any += 1
                alt_reads[r].append(ch)
        print(f"   unclear answers that change some read: {changed_any}")
    # entries whose gold changes under some alternative
    for r in range(world):
        for ch in alt_reads[r]:
            for s in {k[0] for k in ch}:
                reads = {p: e["label"] for p, e in base_rep[r].get(s, {}).items()}
                reads.update({k[1]: v for k, v in ch.items() if k[0] == s})
                new = replay_z3.grad_labels(reads, names, step=s)
                old = replay_z3.grad_labels({p: e["label"] for p, e in base_rep[r].get(s, {}).items()}, names, step=s)
                for n in names:
                    if new[n] != old[n]:
                        und_local.add((r, s, n))
                        und_applied.add((s, n))
    print("undecided local entries:", len(und_local), " applied entries:", len(und_applied))
    json.dump({"local_gradient": sorted(und_local), "applied": sorted(und_applied), "gap_us": GAP},
              open(os.path.join(run, "bug_traced", "pool_undecided.json"), "w"))
    json.dump({r: {s: d for s, d in v.items()} for r, v in cleared.items()},
              open(os.path.join(run, "bug_traced", "pool_cleared_reads.json"), "w"))


if __name__ == "__main__":
    main()
