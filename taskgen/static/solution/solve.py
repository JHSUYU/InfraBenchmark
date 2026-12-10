"""Reference solution. Reads only files the agent can see (under /app). Standard library only.

usage: solve.py                       writes /app/answer.json
       solve.py --dump-all FILE       the two tables only (used by the task authors to cross-check)

Part 1 (source) is the result of reading src/deepspeed/runtime/zero/stage_1_and_2.py:

  * backward() allocates two gradient buffers, self.ipg_buffer[0] and [1], when
    overlap_comm is on, and sets self.ipg_index = 0.
  * The gradient hook of every parameter ends up in
    reduce_independent_p_g_buckets_and_remove_grads(). If the parameter does not
    fit into the current bucket any more, it first calls reduce_ipg_grads() for
    the bucket collected so far and then switches self.ipg_index to the other
    buffer. Then it copies the parameter's gradient into
    self.ipg_buffer[self.ipg_index], on the current (compute) stream, behind the
    gradients already in the bucket. A parameter that is larger than a whole
    bucket is not copied: it becomes a bucket of its own and is reduced in its
    own gradient memory.
  * reduce_ipg_grads() -> average_tensor() runs the averaging on
    self.reduction_stream: tensor.div_() on the bucket, IN PLACE, then one
    all_reduce per group of destination slices. A group with one slice is
    reduced IN PLACE in the buffer. A group with several slices is first
    concatenated into a temporary tensor (torch.cat), the temporary is reduced,
    and only the slices that belong to this rank's partition are copied back
    into the buffer. Finally the parameters that belong to this rank's
    partition are copied out of the buffer (copy_grads_in_partition); that copy
    is what the rank later applies to the weights.
    Before all this, average_tensor() calls
        stream.wait_stream(current_stream)
    so the reduction stream waits for the compute stream. Nothing ever makes the
    compute stream wait for the reduction stream.
  * So when the hook comes back to a buffer two buckets later, the reduction of
    the previous contents of that buffer may still be queued or running. New
    gradients are then copied over data that has not been reduced or not been
    copied out yet, and a late reduction divides, or overwrites with its result,
    gradients that were copied in for a later bucket.

Part 2 (which gradient is where) comes from src/model.py, src/train.py and the
first line of the logs:

  * model.parameters() order: pos, out_bias (a module's own parameters come
    before those of its sub-modules), tok.weight, then per block ln1.weight,
    ln1.bias, attn.in_proj_weight, attn.in_proj_bias, attn.out_proj.weight,
    attn.out_proj.bias, ln2.weight, ln2.bias, fc1.weight, fc1.bias, fc2.weight,
    fc2.bias, then ln_f.weight, ln_f.bias. The optimizer cuts this flat list
    into world_size equal partitions. That decides which rank applies which
    elements, hence the destination slices.
  * Gradients become available from the output backwards. A gradient is handed
    over when autograd has accumulated ALL contributions to it:
      out_bias, ln_f.weight, ln_f.bias,
      per block (last block first): fc2.bias, fc2.weight, fc1.bias, fc1.weight,
        ln2.weight, ln2.bias, attn.out_proj.bias, attn.out_proj.weight,
        attn.in_proj_bias, attn.in_proj_weight, ln1.weight, ln1.bias,
      pos, tok.weight.
    (Linear: bias before weight. LayerNorm: weight before bias. tok.weight is
    used by the embedding AND by the output projection, so it is complete only
    at the very end.) Filling buckets of reduce_bucket_size elements in this
    order gives the buckets. The number of gradient copies between two hand-offs
    and the sequence of operations on the reduction stream in the trace must
    match; this is checked below for every bucket of every step of every rank.

Part 3 (trace):

  * The compute stream is the stream with most ops; the communication stream is
    the one that runs nccl::* ops; the reduction stream is the third stream, the
    one that is told to wait for events recorded on the compute stream.
  * Every "event_record on compute stream, event_wait of that event on the
    reduction stream" is one call of average_tensor(), i.e. one bucket hand-off.
    After the last hand-off of a step the library waits for the whole device
    (sync_device). A group of hand-offs with the full number of buckets is a
    complete training step; the files run to the end of the program, so the
    complete steps are the LAST ones of the run (the log says how many steps
    the run had).
  * The contents of the buffers are then replayed element by element in the
    order in which the GPU really ran the operations (t_start_us). The compute
    stream's copies of bucket j are guaranteed to run before the reduction of
    bucket j and of later buckets, but they are NOT ordered with respect to the
    reduction-stream operations of earlier buckets. Where such an unordered
    pair touches the same elements and the two ran at the same time (closer
    than GAP_US), the elements are "unknown".
  * handed_over: what a reduction read for a parameter is its own gradient,
    divided exactly once -> intact; or unknown; or something else.
  * applied: what the owning rank copied out must be the result of that
    all_reduce (not yet overwritten by a later bucket), and every rank must
    have handed over its own gradient for that element.
"""
import argparse
import collections
import json
import os
import re

APP = os.environ.get("APP_DIR", "/app")
GAP_US = 50.0

# ------------------------------------------------------------------ model (src/model.py)
VOCAB, DIM, LAYERS, CONTEXT = 4096, 256, 6, 32


def model_parameters():
    """(name, number of elements) in model.parameters() order."""
    ps = [("pos", CONTEXT * DIM), ("out_bias", VOCAB), ("tok.weight", VOCAB * DIM)]
    for k in range(LAYERS):
        b = f"blocks.{k}."
        ps += [(b + "ln1.weight", DIM), (b + "ln1.bias", DIM), (b + "attn.in_proj_weight", 3 * DIM * DIM),
               (b + "attn.in_proj_bias", 3 * DIM), (b + "attn.out_proj.weight", DIM * DIM),
               (b + "attn.out_proj.bias", DIM), (b + "ln2.weight", DIM), (b + "ln2.bias", DIM),
               (b + "fc1.weight", 4 * DIM * DIM), (b + "fc1.bias", 4 * DIM), (b + "fc2.weight", DIM * 4 * DIM),
               (b + "fc2.bias", DIM)]
    return ps + [("ln_f.weight", DIM), ("ln_f.bias", DIM)]


def backward_order(linear_bias_first=True, norm_weight_first=True, in_proj_bias_first=True, out_proj_bias_first=True):
    """Order in which the gradients are complete during backward.

    The four switches exist only so that the task authors can try the orders that differ from the real
    one in which of a module's two parameters comes first (taskgen/build_task.py, taskgen/test_grader.py)."""

    def pair(first, second, first_first):
        return [first, second] if first_first else [second, first]

    names = ["out_bias"] + pair("ln_f.weight", "ln_f.bias", norm_weight_first)
    for k in reversed(range(LAYERS)):
        b = f"blocks.{k}."
        for m in ("fc2", "fc1"):
            names += pair(b + m + ".bias", b + m + ".weight", linear_bias_first)
        names += pair(b + "ln2.weight", b + "ln2.bias", norm_weight_first)
        names += pair(b + "attn.out_proj.bias", b + "attn.out_proj.weight", out_proj_bias_first)
        names += pair(b + "attn.in_proj_bias", b + "attn.in_proj_weight", in_proj_bias_first)
        names += pair(b + "ln1.weight", b + "ln1.bias", norm_weight_first)
    return names + ["pos", "tok.weight"]


def partition_slices(world):
    """{rank: {name: (first element, number of elements)}}: who applies which elements."""
    params = model_parameters()
    total = sum(n for _, n in params)
    total += (-total) % (2 * world)  # padded to a multiple of 2 * world elements
    psize = total // world
    out, cur = {r: {} for r in range(world)}, 0
    for name, n in params:
        for r in range(world):
            lo, hi = max(cur, r * psize), min(cur + n, (r + 1) * psize)
            if lo < hi:
                out[r][name] = (lo - cur, hi - lo)
        cur += n
    return out


def layout(bucket_size, world, order=None, same_buffer=False):
    """Buckets of one training step, as the library forms them.

    order and same_buffer exist only so that the task authors can compute what
    WRONG assumptions would give (taskgen/test_grader.py)."""
    size = dict(model_parameters())
    owners = partition_slices(world)
    dest = {name: sorted((first, r) for r in range(world) for n2, (first, _) in owners[r].items() if n2 == name)
            for name in size}
    groups_of_names, cur_names, elems = [], [], 0
    for name in (order or backward_order()):
        if elems + size[name] > bucket_size:
            groups_of_names.append(cur_names)
            cur_names, elems = [], 0
        cur_names.append(name)
        elems += size[name]
    groups_of_names.append(cur_names)

    buckets = []
    for j, names in enumerate(groups_of_names):
        oversized = len(names) == 1 and size[names[0]] > bucket_size
        offset, pos = {}, 0
        for n in names:
            offset[n] = pos
            pos += size[n]
        # destination slices (average_tensor): (rank, offset in bucket, elements); neighbours with the same rank merged
        slices, pos, prev = [], 0, None
        for n in names:
            d = dest[n]
            for i, (off, rank) in enumerate(d):
                numel = (d[i + 1][0] if i + 1 < len(d) else size[n]) - off
                if rank == prev:
                    slices[-1] = (rank, slices[-1][1], slices[-1][2] + numel)
                else:
                    slices.append((rank, pos, numel))
                pos += numel
                prev = rank
        # all_reduce calls (allreduce_and_scatter): slices are collected until they exceed the bucket size
        groups, cur_group, numel = [], [], 0
        for s in slices:
            cur_group.append(s)
            numel += s[2]
            if numel > bucket_size:
                groups.append(cur_group)
                cur_group, numel = [], 0
        if cur_group:
            groups.append(cur_group)
        space = "own:" + names[0] if oversized else "buffer0" if same_buffer else f"buffer{j % 2}"
        buckets.append({"params": names, "offset": offset, "elements": pos, "oversized": oversized, "space": space,
                        "groups": groups})
    bucket_of = {n: j for j, b in enumerate(buckets) for n in b["params"]}
    return {"buckets": buckets, "size": size, "owners": owners, "bucket_of": bucket_of, "bucket_size": bucket_size}


# ------------------------------------------------------------------ contents of a piece of GPU memory
X = ("x", )  # certainly not what it should be
U = ("u", )  # unknown
# ("g", parameter, d, k): element i holds element i - d of that parameter's gradient, divided k times
# ("r", j):               element i holds element i of the result of the all_reduce of bucket j


class Space:
    """Run-length description of what each element holds."""

    def __init__(self, n, label):
        self.segs = [[0, n, label]]

    def read(self, lo, hi):
        return [[max(a, lo), min(b, hi), lab] for a, b, lab in self.segs if a < hi and lo < b]

    def write(self, lo, hi, label):
        out = []
        for a, b, lab in self.segs:
            if b <= lo or hi <= a:
                out.append([a, b, lab])
                continue
            if a < lo:
                out.append([a, lo, lab])
            if hi < b:
                out.append([hi, b, lab])
        out.append([lo, hi, label])
        out.sort(key=lambda s: s[0])
        self.segs = out


def _cut(ranges, lo, hi):
    return [(max(a, lo), min(b, hi)) for a, b in ranges if a < hi and lo < b]


def _label_at(segs, i):
    for a, b, lab in segs:
        if a <= i < b:
            return lab
    raise KeyError(i)


# ------------------------------------------------------------------ trace
def load(rank):
    with open(os.path.join(APP, "trace", f"rank{rank}.jsonl")) as f:
        return [json.loads(line) for line in f]


def config():
    """(bucket size, number of ranks, number of training steps of the run) from the log."""
    lines = open(os.path.join(APP, "logs", "run_b.log")).read().splitlines()
    return (int(re.search(r"reduce_bucket_size=(\d+)", lines[0]).group(1)),
            int(re.search(r"world_size=(\d+)", lines[0]).group(1)), sum(bool(re.match(r"step \d+ ", x)) for x in lines))


def groups_of_handoffs(recs):
    """-> [[bucket, ...], ...]: the bucket hand-offs between two device-wide waits, in file order.
    bucket = {"fills": compute-stream copies since the previous hand-off, "red": reduction-side ops}."""
    ops = [r for r in recs if r["type"] == "op"]
    compute = collections.Counter(r["stream"] for r in ops).most_common(1)[0][0]
    comm = collections.Counter(r["stream"] for r in ops if r["name"].startswith("nccl::")).most_common(1)[0][0]
    recorded_on, third = {}, collections.Counter()
    for r in recs:
        if r["type"] == "event_record":
            recorded_on[r["event"]] = r["stream"]
        elif r["type"] == "event_wait" and recorded_on.get(r["event"]) == compute and r["stream"] not in (compute,
                                                                                                         comm):
            third[r["stream"]] += 1
    reduction = third.most_common(1)[0][0]

    out, recorded_on = [], {}
    buckets, fills, active = [], [], None
    for r in recs:
        t = r["type"]
        if t == "event_record":
            recorded_on[r["event"]] = r["stream"]
        elif t == "event_wait":
            if r["stream"] == reduction and recorded_on.get(r["event"]) == compute:
                active = {"fills": fills, "red": []}
                buckets.append(active)
                fills = []
        elif t == "sync_device":
            # The library waits for the whole device once all buckets of the step are handed off.
            if buckets:
                out.append(buckets)
            buckets, fills, active = [], [], None
        elif t == "op":
            if r["stream"] == compute and r["name"] == "aten::copy_":
                fills.append(r)
            elif active is not None and r["stream"] in (reduction, comm) and r["name"] in (
                    "aten::div_", "aten::cat", "nccl::all_reduce", "aten::copy_"):
                active["red"].append(r)
    return out


def complete_steps(recs, L, n_steps):
    """-> {step number: [bucket, ...]} for the steps that are completely in the file."""
    full = []
    for buckets in groups_of_handoffs(recs):
        if len(buckets) != len(L["buckets"]):
            continue  # the step that was cut off (or something that is not a training step)
        n0 = len(L["buckets"][0]["params"])
        if len(buckets[0]["fills"]) < n0:
            continue
        # before the first hand-off of a step the compute stream also does other copies (forward pass,
        # weight update of the previous step): the gradient copies of bucket 0 are the last ones
        buckets[0] = {"fills": buckets[0]["fills"][-n0:], "red": buckets[0]["red"]}
        full.append(buckets)
    return {n_steps - len(full) + i: b for i, b in enumerate(full)}


def replay_step(buckets, L, me, gap_us):
    """One rank, one step. -> (handed_over, fed, stored)
    handed_over {parameter: "intact" | "corrupted" | "unknown"}
    fed         {bucket: segments that went into its all_reduce(s)}, in bucket coordinates
    stored      {parameter: segments the rank copied out for its own partition}, in bucket coordinates"""
    events = []  # one per GPU operation that matters
    for j, (seen, B) in enumerate(zip(buckets, L["buckets"])):
        assert len(seen["fills"]) == (0 if B["oversized"] else len(B["params"])), ("gradient copies", j)
        for op, name in zip(seen["fills"], B["params"]):
            lo = B["offset"][name]
            events.append({"kind": "fill", "op": op, "j": j, "space": B["space"], "name": name, "r": [],
                           "w": [(lo, lo + L["size"][name])]})
        red = iter(seen["red"])

        def take(name, red=red, j=j):
            op = next(red)
            assert op["name"] == name, (j, op["name"], name)
            return op

        whole = [(0, B["elements"])]
        events.append({"kind": "div", "op": take("aten::div_"), "j": j, "space": B["space"], "r": whole, "w": whole})
        for group in B["groups"]:
            ranges = [(lo, lo + n) for _, lo, n in group]
            if len(group) == 1:
                events.append({"kind": "allreduce", "op": take("nccl::all_reduce"), "j": j, "space": B["space"],
                               "r": ranges, "w": ranges})
            else:
                # torch.cat into a temporary, all_reduce on the temporary, copy back the slices of this rank
                events.append({"kind": "cat", "op": take("aten::cat"), "j": j, "space": B["space"], "r": ranges,
                               "w": []})
                take("nccl::all_reduce")
                for rank, lo, n in group:
                    if rank == me:
                        events.append({"kind": "copy_back", "op": take("aten::copy_"), "j": j, "space": B["space"],
                                       "r": [], "w": [(lo, lo + n)]})
        mine = [n for n in B["params"] if n in L["owners"][me]]
        for name in mine:  # copy_grads_in_partition: the whole parameter is copied out
            lo = B["offset"][name]
            events.append({"kind": "store", "op": take("aten::copy_"), "j": j, "space": B["space"], "name": name,
                           "r": [(lo, lo + L["size"][name])], "w": []})
        assert not list(red), ("unexpected operations on the reduction stream", j)

    # ---- pairs without a guaranteed order that ran at the same time: a copy of bucket jf (compute stream)
    #      and a reduction-stream operation of an EARLIER bucket jb < jf
    poison_r, poison_w = collections.defaultdict(list), collections.defaultdict(list)
    fills = [e for e in events if e["kind"] == "fill"]
    for b in events:
        if b["kind"] == "fill":
            continue
        for f in fills:
            if f["j"] <= b["j"] or f["space"] != b["space"]:
                continue
            fo, bo = f["op"], b["op"]
            if not (fo["t_start_us"] < bo["t_end_us"] + gap_us and bo["t_start_us"] < fo["t_end_us"] + gap_us):
                continue
            (lo, hi), = f["w"]
            poison_r[id(b)] += _cut(b["r"], lo, hi)
            both = _cut(b["w"], lo, hi)
            poison_w[id(b)] += both
            poison_w[id(f)] += both

    # ---- replay in the order in which the GPU ran the operations
    spaces = {}
    for B in L["buckets"]:
        if B["oversized"]:
            spaces[B["space"]] = Space(B["elements"], ("g", B["params"][0], 0, 0))  # the gradient itself
        else:
            spaces.setdefault(B["space"], Space(L["bucket_size"], X))  # freshly allocated buffer
    fed, stored = collections.defaultdict(list), {}

    def read(e, lo, hi):
        tmp = Space(hi, X)
        tmp.segs = spaces[e["space"]].read(lo, hi)
        for a, b in _cut(poison_r[id(e)] + poison_w[id(e)], lo, hi):
            tmp.write(a, b, U)
        return tmp.segs

    for e in sorted(events, key=lambda e: (e["op"]["t_start_us"], e["op"]["seq"])):
        sp = spaces[e["space"]]
        if e["kind"] == "fill":
            (lo, hi), = e["w"]
            sp.write(lo, hi, ("g", e["name"], lo, 0))
        elif e["kind"] == "div":
            (lo, hi), = e["w"]
            for a, b, lab in read(e, lo, hi):
                sp.write(a, b, ("g", lab[1], lab[2], lab[3] + 1) if lab[0] == "g" else U if lab == U else X)
        elif e["kind"] == "cat":
            for lo, hi in e["r"]:
                fed[e["j"]] += read(e, lo, hi)
        elif e["kind"] == "allreduce":
            (lo, hi), = e["w"]
            fed[e["j"]] += read(e, lo, hi)
            sp.write(lo, hi, ("r", e["j"]))  # now holds the sum over the ranks
        elif e["kind"] == "copy_back":
            (lo, hi), = e["w"]
            sp.write(lo, hi, ("r", e["j"]))
        elif e["kind"] == "store":
            (lo, hi), = e["r"]
            stored[e["name"]] = read(e, lo, hi)
        for a, b in poison_w[id(e)]:
            sp.write(a, b, U)

    handed = {}
    for j, B in enumerate(L["buckets"]):
        assert sum(b - a for a, b, _ in fed[j]) == B["elements"], ("not every element was reduced once", j)
        for name in B["params"]:
            lo = B["offset"][name]
            hi = lo + L["size"][name]
            wrong = unknown = False
            for a, b, lab in fed[j]:
                if a < hi and lo < b:
                    if lab == U:
                        unknown = True
                    elif lab != ("g", name, lo, 1):
                        wrong = True
            handed[name] = "corrupted" if wrong else "unknown" if unknown else "intact"
    return handed, dict(fed), stored


def applied_step(per_rank, L):
    """per_rank: {rank: (handed, fed, stored)} of one step -> {parameter: "correct" | "wrong" | "unknown"}"""
    out = {}
    for name in L["size"]:
        j = L["bucket_of"][name]
        base = L["buckets"][j]["offset"][name]
        own = ("g", name, base, 1)
        wrong = unknown = False
        for r, (_, _, stored) in per_rank.items():
            if name not in L["owners"][r]:
                continue
            first, n = L["owners"][r][name]
            lo, hi = base + first, base + first + n
            for a, b, lab in stored[name]:
                a, b = max(a, lo), min(b, hi)
                if a >= b:
                    continue
                if lab == U:
                    unknown = True
                    continue
                if lab != ("r", j):
                    wrong = True
                    continue
                # the result of the right all_reduce: what did the ranks put into it?
                points = {a, b}
                for _, fed, _ in per_rank.values():
                    for x, y, _ in fed[j]:
                        points |= {p for p in (x, y) if a < p < b}
                points = sorted(points)
                for x, y in zip(points, points[1:]):
                    labs = [_label_at(fed[j], x) for _, fed, _ in per_rank.values()]
                    if any(lab2 != own and lab2 != U for lab2 in labs):
                        wrong = True
                    elif any(lab2 == U for lab2 in labs):
                        unknown = True
        out[name] = "wrong" if wrong else "unknown" if unknown else "correct"
    return out


def solve(gap_us=GAP_US, **layout_args):
    """-> (handed_over {rank: {step: table}}, applied {step: table})"""
    bucket_size, world, n_steps = config()
    L = layout(bucket_size, world, **layout_args)
    per_rank = {}
    for rank in range(world):
        steps = complete_steps(load(rank), L, n_steps)
        per_rank[rank] = {s: replay_step(b, L, rank, gap_us) for s, b in steps.items()}
    common = sorted(set.intersection(*[set(v) for v in per_rank.values()]))
    names = [n for n, _ in model_parameters()]
    handed = {r: {s: {n: per_rank[r][s][0][n] for n in names} for s in common} for r in per_rank}
    applied = {}
    for s in common:
        table = applied_step({r: per_rank[r][s] for r in per_rank}, L)
        applied[s] = {n: table[n] for n in names}
    return handed, applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap-us", type=float, default=GAP_US)
    ap.add_argument("--dump-all")
    args = ap.parse_args()
    handed, applied = solve(args.gap_us)
    if args.dump_all:
        json.dump({"handed_over": handed, "applied": applied}, open(args.dump_all, "w"))
        return
    questions = json.load(open(os.path.join(APP, "questions.json")))
    counts = collections.Counter(v for t in applied.values() for v in t.values())
    answers_applied = []
    for q in questions["applied"]:
        if q["step"] not in applied:  # not completely contained in the trace of every rank
            answers_applied.append(dict(q, value="not_recorded"))
            continue
        e = dict(q, value=applied[q["step"]][q["tensor"]])
        if e["value"] == "wrong":
            e["bad_ranks"] = [r for r in sorted(handed) if handed[r][q["step"]][q["tensor"]] == "corrupted"]
        answers_applied.append(e)
    answer = {
        "source_file": "deepspeed/runtime/zero/stage_1_and_2.py",
        "function": "average_tensor",
        "buffer": "ipg_buffer",
        "handed_over": [dict(q, value=handed[q["rank"]][q["step"]][q["tensor"]] if q["step"] in applied else
                             "not_recorded") for q in questions["handed_over"]],
        "applied": answers_applied,
        "explanation":
        ("With overlap_comm the optimizer alternates between two gradient buffers (ipg_buffer[0], ipg_buffer[1]). "
         "average_tensor() makes the reduction stream wait for the compute stream, but the compute stream never "
         "waits for the reduction stream. When reduce_independent_p_g_buckets_and_remove_grads() switches back to "
         "a buffer, the reduction of its previous contents may not have run yet. New gradients are copied over "
         "data that has not been reduced or copied out, and late reductions (div_ and all_reduce work in place) "
         "divide or overwrite gradients of later buckets. How it turns out depends on timing, hence the "
         f"run-to-run differences. Complete steps in the trace: {sorted(applied)}; applied gradients over all of "
         f"them: {dict(counts)}."),
    }
    with open(os.path.join(APP, "answer.json"), "w") as f:
        json.dump(answer, f, indent=1)
    print(json.dumps({k: v for k, v in answer.items() if k not in ("handed_over", "applied")}, indent=1))


if __name__ == "__main__":
    main()
