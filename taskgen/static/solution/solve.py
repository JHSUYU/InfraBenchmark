"""Reference solution. Reads only files the agent can see (under /app). Standard library only.

usage: solve.py --rank R --step S        (the rank and step named in the task)
       solve.py --dump-all FILE          (classification of every rank/step; used
                                          by the task authors to cross-check)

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
    own gradient memory (extra_large_param_to_reduce). The buffer index is
    switched for such a bucket all the same.
  * reduce_ipg_grads() -> average_tensor() runs the averaging on
    self.reduction_stream: tensor.div_() on the bucket, IN PLACE, then one
    all_reduce per group of destination slices (allreduce_and_scatter ->
    allreduce_bucket). A group with one slice is reduced IN PLACE in the buffer.
    A group with several slices is first concatenated into a temporary tensor
    (torch.cat), the temporary is reduced, and only the slices that belong to
    this rank's partition are copied back into the buffer.
    Before all this, average_tensor() calls
        stream.wait_stream(current_stream)
    so the reduction stream waits for the compute stream. Nothing ever makes the
    compute stream wait for the reduction stream.
  * So when the hook comes back to a buffer two buckets later, the reduction of
    the previous contents of that buffer may still be queued or running. New
    gradients are then copied over data that has not been reduced yet, and a
    late reduction divides, or overwrites with its result, gradients that were
    copied in for a later bucket.

Part 2 (which gradient is where) comes from src/model.py, src/train.py and the
first line of the logs:

  * model.parameters() order: in_proj.weight, in_proj.bias, then per block
    gamma, fc1.weight, fc1.bias, fc2.weight, fc2.bias (a module's own parameters
    come before those of its sub-modules), then head.weight, head.bias.
    The optimizer cuts this flat list into world_size equal partitions. That
    decides the destination rank(s) of every parameter, hence the slices.
  * Gradients become available from the output backwards: head.bias,
    head.weight, then per block (last block first) gamma, fc2.bias, fc2.weight,
    fc1.bias, fc1.weight, finally in_proj.bias, in_proj.weight. Filling buckets
    of reduce_bucket_size elements in this order gives the buckets. The number
    of gradient copies between two hand-offs in the trace must match (checked
    below for every bucket of every step - a different order would not match).

Part 3 (trace):

  * The compute stream is the stream with most ops; the communication stream is
    the one that runs nccl::* ops; the reduction stream is the third stream, the
    one that is told to wait for events recorded on the compute stream.
  * Every "event_record on compute stream, event_wait of that event on the
    reduction stream" is one call of average_tensor(), i.e. one bucket hand-off.
    Hand-off number j of a training step is bucket j; it uses buffer j % 2
    unless it is an oversized parameter.
  * The contents of the two buffers are then replayed element by element in the
    order in which the GPU really ran the operations (t_start_us). The compute
    stream's copies of bucket j are guaranteed to run before the reduction of
    bucket j and of later buckets, but they are NOT ordered with respect to the
    reductions of earlier buckets. Where such an unordered pair touches the same
    elements and the two ran at the same time (closer than GAP_US), the elements
    are "unknown".
  * What a reduction read for a parameter is then: its own gradient, divided
    exactly once -> fine; unknown; or something else (the gradient of another
    parameter, a gradient divided twice or not at all, or the result of an
    earlier all_reduce).
"""
import argparse
import collections
import json
import os
import re

APP = os.environ.get("APP_DIR", "/app")
GAP_US = 50.0

# ------------------------------------------------------------------ model (src/model.py)
IN_DIM, DIM, OUT_DIM = 160, 320, 48
HIDDEN = (128, 640, 256, 896, 192, 448)


def model_parameters():
    """(name, number of elements) in model.parameters() order."""
    ps = [("in_proj.weight", DIM * IN_DIM), ("in_proj.bias", DIM)]
    for k, h in enumerate(HIDDEN):
        ps += [(f"blocks.{k}.gamma", DIM), (f"blocks.{k}.fc1.weight", h * DIM), (f"blocks.{k}.fc1.bias", h),
               (f"blocks.{k}.fc2.weight", DIM * h), (f"blocks.{k}.fc2.bias", DIM)]
    return ps + [("head.weight", OUT_DIM * DIM), ("head.bias", OUT_DIM)]


def backward_order():
    """Order in which the gradients become available during backward."""
    names = ["head.bias", "head.weight"]
    for k in reversed(range(len(HIDDEN))):
        names += [f"blocks.{k}.gamma", f"blocks.{k}.fc2.bias", f"blocks.{k}.fc2.weight", f"blocks.{k}.fc1.bias",
                  f"blocks.{k}.fc1.weight"]
    return names + ["in_proj.bias", "in_proj.weight"]


def layout(bucket_size, world, order=None, buffer_rule="every_bucket"):
    """Buckets of one training step, as the library forms them.

    order and buffer_rule exist only so that the task authors can compute what
    WRONG assumptions would give (taskgen/test_grader.py)."""
    params = model_parameters()
    size = dict(params)
    # partitions of the flat parameter list (padded to a multiple of 2 * world elements)
    total = sum(size.values())
    total += (-total) % (2 * world)
    psize = total // world
    dest, in_partition, cur = {}, collections.defaultdict(set), 0
    for name, n in params:  # get_partition_info / initialize_gradient_partition
        d = [(cur // psize, 0)]
        d += [(p, p * psize - cur) for p in range(world) if cur < p * psize < cur + n]
        dest[name] = sorted(d, key=lambda t: t[1])
        for p, _ in d:
            in_partition[p].add(name)
        cur += n

    # buckets (reduce_independent_p_g_buckets_and_remove_grads)
    groups_of_names, cur_names, elems = [], [], 0
    for name in (order or backward_order()):
        if elems + size[name] > bucket_size:
            groups_of_names.append(cur_names)
            cur_names, elems = [], 0
        cur_names.append(name)
        elems += size[name]
    groups_of_names.append(cur_names)

    buckets, n_buffered = [], 0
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
            for i, (rank, off) in enumerate(d):
                numel = (d[i + 1][1] if i + 1 < len(d) else size[n]) - off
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
        if oversized:
            space = "own:" + names[0]
        elif buffer_rule == "every_bucket":
            space = f"buffer{j % 2}"
        else:  # wrong assumption: only buckets that use a buffer switch the buffer
            space = f"buffer{n_buffered % 2}"
            n_buffered += 1
        buckets.append({"params": names, "offset": offset, "elements": pos, "oversized": oversized, "space": space,
                        "groups": groups})
    return {"buckets": buckets, "size": size, "in_partition": in_partition, "bucket_size": bucket_size}


# ------------------------------------------------------------------ contents of a piece of GPU memory
X = ("x", )  # certainly not what it should be
U = ("u", )  # unknown


class Space:
    """Run-length description of what each element holds.
    ("g", parameter, d, k): element i holds element i - d of that parameter's gradient, divided k times."""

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


# ------------------------------------------------------------------ trace
def load(rank):
    with open(os.path.join(APP, "trace", f"rank{rank}.jsonl")) as f:
        return [json.loads(line) for line in f]


def config():
    line = open(os.path.join(APP, "logs", "run_a.log")).readline()
    return (int(re.search(r"reduce_bucket_size=(\d+)", line).group(1)),
            int(re.search(r"world_size=(\d+)", line).group(1)))


def steps_of(recs):
    """-> {step: [bucket, ...]}, bucket = {"fills": [op, ...], "red": [op, ...]} in hand-off order."""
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

    out, recorded_on = {}, {}
    st = {"step": None, "buckets": [], "fills": [], "active": None, "in_backward": False}
    for r in recs:
        t = r["type"]
        if t == "step_begin":
            st = {"step": r["step"], "buckets": [], "fills": [], "active": None, "in_backward": True}
            out[r["step"]] = st["buckets"]
        elif t == "event_record":
            recorded_on[r["event"]] = r["stream"]
        elif t == "event_wait":
            if st["in_backward"] and r["stream"] == reduction and recorded_on.get(r["event"]) == compute:
                st["active"] = {"fills": st["fills"], "red": []}
                st["buckets"].append(st["active"])
                st["fills"] = []
        elif t == "sync_device":
            # The library waits for the whole device once all buckets of the step are handed off.
            # (Other device-wide waits can occur before the first hand-off, e.g. from timers.)
            if st["buckets"]:
                st["in_backward"], st["active"] = False, None
        elif t == "op" and st["in_backward"]:
            if r["stream"] == compute and r["name"] == "aten::copy_":
                st["fills"].append(r)
            elif st["active"] is not None and r["stream"] in (reduction, comm) and r["name"] in (
                    "aten::div_", "aten::cat", "nccl::all_reduce", "aten::copy_"):
                st["active"]["red"].append(r)
    return {s: b for s, b in out.items() if b}


def classify_step(buckets, L, me, gap_us):
    """-> {parameter: "intact" | "corrupted" | "unknown"} for one rank and one step."""
    assert len(buckets) == len(L["buckets"]), (len(buckets), len(L["buckets"]))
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
        rest = list(red)  # copies into the rank's own partition buffer: they only read
        assert all(op["name"] == "aten::copy_" for op in rest), j
        assert len(rest) == sum(n in L["in_partition"][me] for n in B["params"]), ("partition copies", j)

    # ---- pairs without a guaranteed order that ran at the same time: a copy of bucket jf (compute stream)
    #      and an operation of the reduction of an EARLIER bucket jb < jf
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
    fed = collections.defaultdict(list)  # bucket -> segments that went into its all_reduce(s)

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
                sp.write(a, b, ("g", lab[1], lab[2], lab[3] + 1) if lab[0] == "g" else lab)
        elif e["kind"] == "cat":
            for lo, hi in e["r"]:
                fed[e["j"]] += read(e, lo, hi)
        elif e["kind"] == "allreduce":
            (lo, hi), = e["w"]
            fed[e["j"]] += read(e, lo, hi)
            sp.write(lo, hi, X)  # now holds the sum over the ranks
        elif e["kind"] == "copy_back":
            (lo, hi), = e["w"]
            sp.write(lo, hi, X)
        for a, b in poison_w[id(e)]:
            sp.write(a, b, U)

    out = {}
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
            out[name] = "corrupted" if wrong else "unknown" if unknown else "intact"
    return out


def classify(rank, gap_us=GAP_US, **layout_args):
    bucket_size, world = config()
    L = layout(bucket_size, world, **layout_args)
    return {step: classify_step(buckets, L, rank, gap_us) for step, buckets in steps_of(load(rank)).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int)
    ap.add_argument("--step", type=int)
    ap.add_argument("--gap-us", type=float, default=GAP_US)
    ap.add_argument("--dump-all")
    args = ap.parse_args()
    if args.dump_all:
        everything = {}
        rank = 0
        while os.path.exists(os.path.join(APP, "trace", f"rank{rank}.jsonl")):
            everything[rank] = classify(rank, args.gap_us)
            rank += 1
        json.dump(everything, open(args.dump_all, "w"))
        return
    table = classify(args.rank, args.gap_us)[args.step]
    table = {name: table[name] for name, _ in model_parameters()}
    counts = collections.Counter(table.values())
    answer = {
        "source_file": "deepspeed/runtime/zero/stage_1_and_2.py",
        "function": "average_tensor",
        "buffer": "ipg_buffer",
        "handed_over": table,
        "explanation":
        ("With overlap_comm the optimizer alternates between two gradient buffers (ipg_buffer[0], ipg_buffer[1]). "
         "average_tensor() makes the reduction stream wait for the compute stream, but the compute stream never "
         "waits for the reduction stream. When reduce_independent_p_g_buckets_and_remove_grads() switches back to "
         "a buffer, the reduction of its previous contents may not have run yet. New gradients are copied over "
         "data that has not been reduced, and late reductions (div_ and all_reduce work in place) divide or "
         "overwrite gradients of later buckets. How it turns out depends on timing, hence the run-to-run "
         f"differences. For rank {args.rank}, step {args.step}: {dict(counts)}."),
    }
    with open(os.path.join(APP, "answer.json"), "w") as f:
        json.dump(answer, f, indent=1)
    print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main()
