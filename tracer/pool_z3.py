"""Task 2, version 12: the compute stream's large-block pool, replayed with real addresses, and the answers that
wrong beliefs about it give (internal; used by taskgen/z3/build.py and build_dev/z3k_*.py).

Input: a traced run's internal trace (trace/rankN.trace.json, .recorder.json) and the caching allocator's own log
of the same run (trace/rankN.allocator.pickle: torch.cuda.memory._record_memory_history; sizes, streams, real
addresses; no call stacks).

The compute stream's large-pool blocks (> 1 MiB) are placed by a simulation of PyTorch's caching allocator with
real addresses (best fit: smallest block that is large enough, then lowest address; split only if more than 1 MiB
is left; a freed block merges with free neighbours of the same segment; a block freed with a pending stream use
becomes free at its "free_completed"). Memory the pool had before the recording: every address range the log
touches; a range whose first event is an allocation was free at the start (a free range runs on to the next
multiple of 20 MiB from its start, the segment size for 1-10 MiB requests, or to the next range), otherwise it
held one live block of that size.
New segments: as in the log.

Orders of allocations and frees (KINDS):
  real     the order in the log (the simulation reproduces every real address: n_diff counts the others)
  at_swap  belief "the gradient is free as soon as param.grad points into the bucket": the gradient's free is
           moved before the new bucket buffer that the same hook allocates after the copy. (Really the gradient
           is freed when the hook returns: the autograd engine holds the incoming gradient for the hook.)
  no_bufs  belief "only the backward pass allocates": the bucket buffers (torch.empty: no GPU work, not in the
           trace) are left out
  no_clone belief "the bucket copy reads the matmul output" (version 14): AccumulateGrad's contiguous copy of a
           transposed gradient is left out; the matmul output, held until the hook returns, is taken as the
           gradient block
  no_clone_at_swap  the same, with that block free at the .data swap
  no_hold  belief "the first bucket buffer of a backward pass is free once its bucket is reduced and the next buffer
           has replaced it" (version 16): it is held by backward()'s local `buf_0` until the pass has returned
and starting layouts (VARIANTS) a reader could assume, the recording not showing the pool before it started:
  init_high  the blocks that were live before the recording (the first bucket buffer, from the optimizer's
             constructor) lie above all other memory instead of below
  init_big     such a block is 0.99 MiB larger than its tensor (the allocator does not split off <= 1 MiB)
  segs_rising  the new 20+ MiB segments lie above all earlier memory, in the order they were made (in the
               recordings CUDA put them below)
(kind "real_<variant>": the real order on such a layout)

For every copied fc gradient: the first later allocation whose block overlaps the gradient's block, and the first
op that writes that allocation. Answer: "wrong" if that op runs on another stream than the reduce stream and
finishes >= gap before the copy starts, "correct" if it runs on the reduce stream (ordered after the copy) or
starts >= gap after the copy ends (or nothing overlaps), else "unknown".

belief_labels(trace_dir, rank, recs, gaps) -> ({kind: {(step, param): {gap: label}}}, n_diff, n_allocs)
"""
import bisect
import collections
import json
import os
import pickle
import sys


MB = 1 << 20
SMALL = MB
SEG = 20 * MB


class Pool:
    """free / live blocks: {addr: (size, segment id)}"""

    def __init__(self):
        self.free, self.live, self.nseg = {}, {}, 0

    def add_segment(self, addr, size, free=True):
        self.nseg += 1
        (self.free if free else self.live)[addr] = (size, self.nseg)

    def alloc(self, size, new_seg_addr):
        cands = [(s, a) for a, (s, g) in self.free.items() if s >= size]
        if not cands:
            self.add_segment(new_seg_addr(size), SEG if size < 10 * MB else -(-size // (2 * MB)) * 2 * MB)
            cands = [(s, a) for a, (s, g) in self.free.items() if s >= size]
        s, a = min(cands)
        _, g = self.free.pop(a)
        if s - size > SMALL:
            self.free[a + size] = (s - size, g)
            s = size
        self.live[a] = (s, g)
        return a

    def release(self, a):
        s, g = self.live.pop(a)
        nxt = self.free.get(a + s)
        if nxt and nxt[1] == g:
            del self.free[a + s]
            s += nxt[0]
        prv = next(((pa, ps) for pa, (ps, pg) in self.free.items() if pg == g and pa + ps == a), None)
        if prv:
            del self.free[prv[0]]
            a, s = prv[0], prv[1] + s
        self.free[a] = (s, g)


FC = ("fc1.weight", "fc2.weight")
COPY_FN = "__add_grad_to_ipg_bucket"
KINDS = ("real", "at_swap", "no_bufs", "no_clone", "no_clone_at_swap", "no_hold")


VARIANTS = ("as_recorded", "init_high", "init_big", "segs_rising")


def pool_index(trace_dir, rank):
    """The part of the recorder's raw log (rankN.recorder.json, ~120 MB, not kept in git) that the replay needs:
    t0 and every allocation's host time and buffer serial, buffer serial -> [region, offset]. Kept as
    rankN.pool_index.json next to it."""
    path = os.path.join(trace_dir, f"rank{rank}.pool_index.json")
    if not os.path.exists(path):
        rec = json.load(open(os.path.join(trace_dir, f"rank{rank}.recorder.json")))
        idx = {"entries": [{k: e[k] for k in ("kind", "step", "host_us") if k in e}
                           for e in rec["entries"] if e["kind"] == "step_begin" and e["step"] == 0]
                          + [{"kind": "alloc", "host_us": e["host_us"], "buf": e["buf"]}
                             for e in rec["entries"] if e["kind"] == "alloc"],
               "buf_region": rec["buf_region"]}
        with open(path, "w") as f:
            json.dump(idx, f)
    return json.load(open(path))


def belief_labels(trace_dir, rank, recs, gaps=(0.0,), verbose=False, extra_orders=None):
    """extra_orders: optional f(seq, ctx) -> {name: seq}: more orders to label (ctx: ev, pair, alloc_of_done, is_buf,
    t0); their labels come back under their names."""
    base = os.path.join(trace_dir, f"rank{rank}")
    rec = pool_index(trace_dir, rank)
    tr = pickle.load(open(base + ".allocator.pickle", "rb"))
    ev = [e for t in tr if t for e in t]
    t0 = next(e["host_us"] for e in rec["entries"] if e["kind"] == "step_begin" and e["step"] == 0)
    buf_region = {int(k): v for k, v in rec["buf_region"].items()}
    ia = [e for e in rec["entries"] if e["kind"] == "alloc"]
    its = [e["host_us"] for e in ia]
    serial_of = {}
    for i, e in enumerate(ev):
        if e["action"] == "alloc":
            j = bisect.bisect_left(its, e["time_us"])
            if j < len(its) and its[j] - e["time_us"] < 1000:
                serial_of[i] = ia[j]["buf"]
    ops = sorted((r for r in recs if r["type"] == "op"), key=lambda r: r["t_submit_us"])
    subs = [r["t_submit_us"] for r in ops]

    def first_write(i):
        s = serial_of.get(i)
        if s is None or s not in buf_region:
            return None
        rid, off = buf_region[s]
        size = ev[i]["size"]
        k = bisect.bisect_left(subs, ev[i]["time_us"] - t0)
        for r in ops[k:]:
            for w in r.get("writes", ()):
                if w[0] == rid and w[1] < off + size and off < w[1] + w[2]:
                    return r
        return None

    copies = [r for r in recs if r["type"] == "op" and r["name"] == "aten::copy_" and r.get("where")
              and COPY_FN in r["where"][0]]
    reduce_stream = collections.Counter(c["stream"] for c in copies).most_common(1)[0][0]
    bucket_bytes = max(c["reads"][0][2] for c in copies if c["op_param"].endswith(FC))

    L = [i for i, e in enumerate(ev) if e["stream"] == 0 and e["size"] > SMALL and e["action"] in
         ("alloc", "free_requested", "free_completed", "segment_alloc")]
    segs = [(ev[i]["addr"], ev[i]["size"], i) for i in L if ev[i]["action"] == "segment_alloc"]

    def in_new(a):
        return any(s <= a < s + n for s, n, _ in segs)

    live, pair, alloc_of_done = {}, {}, {}
    first_event = {}
    for i in L:
        e = ev[i]
        if e["action"] == "segment_alloc":
            continue
        first_event.setdefault(e["addr"], i)
        if e["action"] == "alloc":
            live[e["addr"]] = i
        elif e["action"] == "free_requested":
            if e["addr"] in live:
                pair.setdefault(live[e["addr"]], {})["req"] = i
        else:
            a = live.pop(e["addr"], None)
            if a is not None:
                pair.setdefault(a, {})["done"] = i
                alloc_of_done[i] = a
    fw = {i: first_write(i) for i in L if ev[i]["action"] == "alloc"}
    is_buf = {i: (w is not None and w["stream"] == reduce_stream) or (w is None and ev[i]["size"] == bucket_bytes)
              for i, w in fw.items()}

    # memory the pool had before the recording: maximal touched old ranges
    touched = sorted((ev[i]["addr"], ev[i]["addr"] + ev[i]["size"]) for i in L
                     if ev[i]["action"] != "segment_alloc" and not in_new(ev[i]["addr"]))
    ranges = []
    for a, b in touched:
        if ranges and a < ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], b)
        else:
            ranges.append([a, b])
    initial = []  # (addr, size, free)
    for a, b in ranges:
        fe = ev[first_event[a]] if a in first_event else None
        if fe is not None and fe["action"] == "alloc":
            # PyTorch makes 20 MiB segments for requests of 1-10 MiB: the free range is taken to end at the next
            # multiple of 20 MiB from its start (a larger request cannot go there)
            initial.append((a, -(-(b - a) // SEG) * SEG, True))
        else:
            initial.append((a, b - a, False))
    # a free range must not run into the next range
    initial.sort()
    for k in range(len(initial) - 1):
        a, s, f = initial[k]
        if f and a + s > initial[k + 1][0]:
            initial[k] = (a, initial[k + 1][0] - a, f)

    # Other starting layouts a reader could assume (the recording does not show the pool before it started):
    #   init_high  the blocks that were live before the recording (the first bucket buffer, from the optimizer's
    #              constructor) lie above all other memory instead of below
    #   init_big   such a block is 0.99 MiB larger than its tensor (the allocator does not split off <= 1 MiB)
    def initial_for(variant):
        if variant == "as_recorded":
            return initial
        out = []
        for a, size, free in initial:
            if free:
                out.append((a, size, free))
            elif variant == "init_high":
                out.append((a + (1 << 50), size, free))
            else:
                out.append((a, size + 1038336, free))
        return out

    # every copied fc gradient: the allocation the bucket copy reads (g) and, if that block was itself filled by a
    # copy on the compute stream from another allocation (AccumulateGrad's contiguous copy of a gradient that does
    # not match the parameter's strides, version 14), that other allocation (src: the matmul output)
    Ltimes = [ev[i]["time_us"] - t0 for i in L]

    def alloc_of_region(rd, before_us):
        k = bisect.bisect_left(Ltimes, before_us)
        for i in reversed(L[:k]):
            if ev[i]["action"] == "alloc":
                s = serial_of.get(i)
                if s in buf_region and buf_region[s][0] == rd[0] and buf_region[s][1] == rd[1]:
                    return i
        return None

    grad_blocks = {}
    for c in copies:
        if not c["op_param"].endswith(FC):
            continue
        g = alloc_of_region(c["reads"][0], c["t_submit_us"])
        assert g is not None, ("copy without its gradient's allocation", c["seq"])
        w = fw.get(g)
        src = None
        if w is not None and w["name"] == "aten::copy_" and w["stream"] != reduce_stream and w.get("reads"):
            src = alloc_of_region(w["reads"][0], w["t_submit_us"])
        grad_blocks[c["seq"]] = (g, src)
    clones = {g for g, src in grad_blocks.values() if src is not None}

    acc_ops = sorted((r for r in recs if r["type"] == "op" and (r.get("reads") or r.get("writes"))),
                     key=lambda r: r["t_submit_us"])
    acc_subs = [r["t_submit_us"] for r in acc_ops]

    def last_access_end(g, before_us):
        """GPU end of the last op issued before before_us (trace time) that read or wrote g's block."""
        rid, off = buf_region[serial_of[g]]
        size = ev[g]["size"]
        end = 0.0
        for r in acc_ops[bisect.bisect_left(acc_subs, ev[g]["time_us"] - t0):bisect.bisect_right(acc_subs, before_us)]:
            for x in list(r.get("reads", ())) + list(r.get("writes", ())):
                if x[0] == rid and x[1] < off + size and off < x[1] + x[2]:
                    end = max(end, r["t_end_us"])
        return end

    def swap_early(seq):
        out = list(seq)
        k = 1
        while k < len(out):
            a, b = out[k - 1], out[k]
            g = alloc_of_done.get(b)
            if (ev[a]["action"] == "alloc" and is_buf.get(a) and ev[b]["action"] == "free_completed"
                    and g is not None and not is_buf.get(g, True)
                    and ev[pair[g]["req"]]["time_us"] >= ev[a]["time_us"]):
                out[k - 1:k + 1] = [b, a]
                k += 1
            k += 1
        return out

    def order(kind):
        seq = [i for i in L if ev[i]["action"] != "free_requested"]
        if kind == "no_bufs":
            drop = {i for i in seq if ev[i]["action"] == "alloc" and is_buf.get(i)}
            drop |= {pair[a]["done"] for a in drop if "done" in pair.get(a, {})}
            return [i for i in seq if i not in drop]
        if kind == "at_swap":
            return swap_early(seq)
        if kind == "no_hold":
            # a bucket buffer whose free came long after the next buffer had replaced it (held by backward()'s
            # local `buf_0` until the pass returns, version 16) taken as free once it was replaced and the GPU had
            # finished with it: before the first allocation after both
            out = list(seq)
            for g in [i for i in seq if ev[i]["action"] == "alloc" and is_buf.get(i) and fw.get(i) is not None]:
                done, req = pair.get(g, {}).get("done"), pair.get(g, {}).get("req")
                if done is None or req is None:
                    continue
                tw = fw[g]["t_submit_us"] + t0
                nxt = next((i for i in out if ev[i]["action"] == "alloc" and is_buf.get(i) and i != g
                            and ev[i]["time_us"] > tw), None)
                if nxt is None or ev[req]["time_us"] - ev[nxt]["time_us"] < 1000:
                    continue  # freed together with the swap: not held
                tfree = max(ev[nxt]["time_us"], last_access_end(g, ev[req]["time_us"] - t0) + t0)
                k = next((n for n, i in enumerate(out) if ev[i]["action"] == "alloc" and ev[i]["time_us"] >= tfree),
                         None)
                if k is None or k >= out.index(done):
                    continue
                out.remove(done)
                out.insert(k, done)
            return out
        if kind.startswith("no_clone"):
            drop = clones | {pair[a]["done"] for a in clones if "done" in pair.get(a, {})}
            seq = [i for i in seq if i not in drop]
            return swap_early(seq) if kind == "no_clone_at_swap" else seq
        return seq

    def place(seq, variant="as_recorded"):
        pool = Pool()
        shift = {}
        for (a, size, free), (a2, size2, free2) in zip(initial, initial_for(variant)):
            pool.add_segment(a2, size2, free2)
            if a2 != a:
                shift[a] = a2
        seg_at = {i: (s, n) for s, n, i in segs}
        if variant == "segs_rising":
            # CUDA gave this run's new large segments addresses BELOW the memory it already had; a reader may
            # assume rising addresses: every new segment of >= 20 MiB above all earlier memory, in allocation order
            for k, (s_, n, i) in enumerate(sorted((x for x in segs if x[1] >= SEG), key=lambda x: x[2])):
                seg_at[i] = ((1 << 52) + k * (1 << 40), n)
        where = {}
        pending_seg = []
        fake = [1 << 60]
        for i in seq:
            e = ev[i]
            if e["action"] == "segment_alloc":
                pending_seg.append(seg_at[i])
                continue
            if e["action"] == "alloc":

                def new_seg(size):
                    for k, (s, n) in enumerate(pending_seg):
                        if n >= size:
                            pending_seg.pop(k)
                            return s
                    fake[0] += 64 * SEG
                    return fake[0]
                where[i] = pool.alloc(e["size"], new_seg)
            else:
                a = alloc_of_done.get(i)
                if a is not None and a in where:
                    pool.release(where[a])
                elif a is None and shift.get(e["addr"], e["addr"]) in pool.live:
                    pool.release(shift.get(e["addr"], e["addr"]))  # a block that was live before the recording
        return where

    res = {}
    for kind in KINDS:
        seq = order(kind)
        res[kind] = (seq, {x: k for k, x in enumerate(seq)}, place(seq))
    for v in VARIANTS[1:]:
        seq = order("real")
        res["real_" + v] = (seq, {x: k for k, x in enumerate(seq)}, place(seq, v))
    if extra_orders:
        ctx = {"ev": ev, "pair": pair, "alloc_of_done": alloc_of_done, "is_buf": is_buf, "t0": t0, "fw": fw}
        for name, seq in extra_orders(order("real"), ctx).items():
            res[name] = (seq, {x: k for k, x in enumerate(seq)}, place(seq))
    seq, pos, where = res["real"]
    diff = [i for i in where if where[i] != ev[i]["addr"]]
    if verbose:
        print(f"rank {rank}: simulated {len(where)} allocations, {len(diff)} at another address than the real one")
        for i in diff[:5]:
            print("   e.g.", i, ev[i]["size"] / MB, hex(ev[i]["addr"]), hex(where[i]))

    def overwriter(kind, g):
        seq, pos, where = res[kind]
        done = pair.get(g, {}).get("done")
        if done is None or g not in where or done not in pos:
            return None
        a, size = where[g], ev[g]["size"]
        for i in seq[pos[done] + 1:]:
            if ev[i]["action"] == "alloc" and i in where and where[i] < a + size and a < where[i] + ev[i]["size"]:
                return i
        return None

    def claimers(kind, g, until_us):
        """Every later allocation that takes a part of g's block not yet taken by an earlier one (allocated before
        until_us, in the order of kind). The first one alone is what overwriter() looks at."""
        seq, pos, where = res[kind]
        done = pair.get(g, {}).get("done")
        if done is None or g not in where or done not in pos:
            return []
        free = [(where[g], where[g] + ev[g]["size"])]
        out = []
        for i in seq[pos[done] + 1:]:
            if ev[i]["time_us"] - t0 > until_us or not free:
                break
            if ev[i]["action"] != "alloc" or i not in where:
                continue
            lo, hi = where[i], where[i] + ev[i]["size"]
            rest, hit = [], False
            for a1, a2 in free:
                o1, o2 = max(a1, lo), min(a2, hi)
                if o1 < o2:
                    hit = True
                    rest += [x for x in ((a1, o1), (o2, a2)) if x[0] < x[1]]
                else:
                    rest.append((a1, a2))
            if hit:
                out.append(i)
            free = rest
        return out

    out = collections.defaultdict(dict)
    if os.environ.get("Z3_ALL_CLAIMS"):
        for c in copies:
            if not c["op_param"].endswith(FC):
                continue
            g, src = grad_blocks[c["seq"]]
            cl = claimers("real", g, c["t_end_us"])
            labs = []
            for j in cl:
                w = fw.get(j)
                if w is None or w["stream"] == reduce_stream:
                    labs.append("correct")
                elif w["t_end_us"] <= c["t_start_us"]:
                    labs.append("wrong")
                elif w["t_start_us"] >= c["t_end_us"]:
                    labs.append("correct")
                else:
                    labs.append("unknown")
            first = labs[0] if labs else "correct"
            every = "wrong" if "wrong" in labs else "unknown" if "unknown" in labs else "correct"
            if first != every or os.environ.get("Z3_SHOW_ENTRY") == f"{rank}|{c['step']}|{c['op_param']}":
                print(f"ALL_CLAIMS rank {rank} step {c['step']} {c['op_param']}: first {first}, every claimer {every}:",
                      [(ev[j]["size"], hex(ev[j]["addr"]), labs[k]) for k, j in enumerate(cl)])
    for c in copies:
        if not c["op_param"].endswith(FC):
            continue
        g, src = grad_blocks[c["seq"]]
        for kind in res:
            j = overwriter(kind, src if kind.startswith("no_clone") and src is not None else g)
            w = fw.get(j) if j is not None else None
            labs = {}
            for gap in gaps:
                if w is None or w["stream"] == reduce_stream:
                    labs[gap] = "correct"
                elif w["t_end_us"] + gap <= c["t_start_us"]:
                    labs[gap] = "wrong"
                elif w["t_start_us"] >= c["t_end_us"] + gap:
                    labs[gap] = "correct"
                else:
                    labs[gap] = "unknown"
            out[kind][(c["step"], c["op_param"])] = labs
    return dict(out), len(diff), len(where)


def close_moves(recs, max_margin_us):
    """For belief_labels(extra_orders=...): every block freed with a pending stream use whose freeing work ended
    (GPU time: the last op of the reduce stream or of the reduce-scatter's stream issued before the free) less than
    max_margin_us before or after the large allocation next to its free_completed in the log, moved across that
    allocation. Returns (extra_orders function, info {name: (margin_us, block size)})."""
    ops = sorted((r for r in recs if r["type"] == "op"), key=lambda r: r["t_submit_us"])
    copies = [r for r in ops if r["name"] == "aten::copy_" and r.get("where") and COPY_FN in r["where"][0]]
    reduce_stream = collections.Counter(c["stream"] for c in copies).most_common(1)[0][0]
    streams = {reduce_stream} | {r["stream"] for r in ops if "reduce_scatter" in r["name"]}
    side = [r for r in ops if r["stream"] in streams]
    subs = [r["t_submit_us"] for r in side]
    info = {}

    def extra(seq, ctx):
        ev, pair, aod, t0 = ctx["ev"], ctx["pair"], ctx["alloc_of_done"], ctx["t0"]
        out = {}
        for k, i in enumerate(seq):
            if ev[i]["action"] != "free_completed" or i not in aod:
                continue
            req = pair[aod[i]].get("req")
            if req is None or ev[i]["time_us"] - ev[req]["time_us"] < 5:
                continue  # freed at once: no pending use
            n = bisect.bisect_right(subs, ev[req]["time_us"] - t0)
            done = max((r["t_end_us"] for r in side[max(0, n - 64):n]), default=0.0)
            for d in (-1, 1):
                j = k + d
                while 0 <= j < len(seq) and ev[seq[j]]["action"] != "alloc":
                    j += d
                if not 0 <= j < len(seq):
                    continue
                margin = abs((ev[seq[j]]["time_us"] - t0) - done)
                if margin >= max_margin_us:
                    continue
                s2 = list(seq)
                s2.pop(k)
                s2.insert(j, i)
                name = f"move{d:+d}_{i}"
                out[name] = s2
                info[name] = (margin, ev[aod[i]]["size"])
        return out

    return extra, info
