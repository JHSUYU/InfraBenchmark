"""Reference solution. Reads only files the agent can see (under /app). Standard library only.

usage: solve.py                       writes /app/answer.json
       solve.py --dump-all FILE       every entry of the three tables (used by the task authors to cross-check)
       solve.py --gap US              threshold for "simultaneous" (default 50)

Part 1 (source), from src/deepspeed/runtime/zero/stage_1_and_2.py:

  * With the optimizer on the CPU and gradient accumulation, every parameter of this rank's partition keeps the
    sum of its (averaged) gradients of the earlier micro-batches of the step in host memory
    (self.accumulated_grads_in_cpu). async_accumulate_grad_in_cpu_via_gpu() adds it to the new gradient:
    accumulate_gradients() copies the host sum into ONE scratch buffer on the GPU that all parameters share
    (self.temp_grad_buffer_for_gpu_offload, first numel(p) elements) and adds that to the gradient;
    copy_gradients_to_cpu() copies the result back to the host sum (not at the last micro-batch).
  * The copy into the scratch buffer runs on a stream of its own (self.offload_copy_stream); the add runs on the
    reduction stream and waits for the copy (wait_stream). Nothing makes the NEXT parameter's copy wait for this
    add. The add sits behind the gradient averaging (NCCL) on the reduction stream, while the copies are
    issued right away on the copy stream: a later parameter's copy can overwrite the first elements of the
    scratch buffer before the add of an earlier parameter has read them. backward() makes the copy stream wait
    for the compute stream once per micro-batch only, which does not help.
  * At the last micro-batch of a step every parameter's add is followed by update_overflow_tracker_for_param_grad(),
    which reads a GPU value on the host (a host wait on the reduction stream) before the next parameter is handled:
    no overtaking there. But what was added there is the host sum of the earlier micro-batches, which can already be
    wrong.
  * micro_step_id starts at 0 and backward() increments it before the gradients are produced, so in the very first
    micro-batch of the run accumulate_gradients() already runs (micro_step_id 1) - with host sums that are still the
    zeros they were created with. Whatever another parameter's copy put into the scratch buffer is zeros as well:
    no harm. step() sets micro_step_id to -1, so in later steps micro-batch 0 adds nothing.
  * Only the first numel(q) elements of the scratch buffer are written by q's copy. What matters for a rank is the
    part of a parameter it owns (the optimizer partition), which for a parameter that crosses a partition border
    does not start at element 0.

Part 2: which trace op is which parameter. The gradients reach the reduction in buckets (as in
reduce_independent_p_g_buckets_and_remove_grads); in each bucket reduce_ipg_grads handles the parameters in the
order they arrived, and only those of this rank's partition get the copy / add / copy-back. Copy durations
(big tensors take tens of microseconds, small ones about one) are checked against the sizes.
"""
import argparse
import bisect
import collections
import json
import os
import re
import sys

APP = os.environ.get("APP_DIR", "/app")
GAP_US = 50.0
# src/model.py
VOCAB, DIM, LAYERS, CONTEXT = 4096, 256, 6, 32
ZERO, OK, BAD, UNK = 0, 1, 2, 3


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


def backward_order(norm_weight_first=True):
    """Order in which the gradients are complete during backward (Linear: bias before weight; LayerNorm: weight
    before bias; tok.weight is used by the embedding and the output projection, so it comes last).

    The switch exists only so that the task authors can try the one order the trace cannot rule out (a
    LayerNorm's weight and bias have the same size, so their copies take the same time)."""
    def ln(w, b):
        return [w, b] if norm_weight_first else [b, w]

    names = ["out_bias"] + ln("ln_f.weight", "ln_f.bias")
    for k in reversed(range(LAYERS)):
        b = f"blocks.{k}."
        names += [b + "fc2.bias", b + "fc2.weight", b + "fc1.bias", b + "fc1.weight"] + \
            ln(b + "ln2.weight", b + "ln2.bias") + \
            [b + "attn.out_proj.bias", b + "attn.out_proj.weight", b + "attn.in_proj_bias", b + "attn.in_proj_weight"] + \
            ln(b + "ln1.weight", b + "ln1.bias")
    return names + ["pos", "tok.weight"]


def partition_slices(world):
    """{rank: {name: (first element, number of elements)}}: who owns which elements."""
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


def handling_order(bucket_size, rank, world, norm_weight_first=True):
    """The parameters of this rank's partition in the order reduce_ipg_grads handles them in one micro-batch."""
    size = dict(model_parameters())
    mine = partition_slices(world)[rank]
    buckets, cur, elems = [], [], 0
    for name in backward_order(norm_weight_first):
        if elems + size[name] > bucket_size:
            buckets.append(cur)
            cur, elems = [], 0
        cur.append(name)
        elems += size[name]
    buckets.append(cur)
    return [n for b in buckets for n in b if n in mine]


def config():
    lines = open(os.path.join(APP, "logs", "run_b.log")).read().splitlines()
    c = lines[0]
    return {"bucket": int(re.search(r"reduce_bucket_size=(\d+)", c).group(1)),
            "world": int(re.search(r"world_size=(\d+)", c).group(1)),
            "accum": int(re.search(r"gradient_accumulation_steps=(\d+)", c).group(1)),
            "steps": sum(bool(re.match(r"step \d+ ", x)) for x in lines)}


def load(rank):
    with open(os.path.join(APP, "trace", f"rank{rank}.jsonl")) as f:
        return [json.loads(line) for line in f]


def happens_before(recs):
    """-> {seq of an op: {stream: highest seq on that stream that is guaranteed to have finished before the op
    starts}}"""
    clocks, events, snap = collections.defaultdict(dict), {}, {}

    def merge(dst, src):
        for k, v in src.items():
            if dst.get(k, -1) < v:
                dst[k] = v

    for r in recs:
        t = r["type"]
        if t in ("op", "event_wait", "event_record") and r["stream"] not in clocks:
            clocks[r["stream"]] = dict(clocks.get("host", {}))
        if t == "op":
            snap[r["seq"]] = dict(clocks[r["stream"]])
            clocks[r["stream"]][r["stream"]] = r["seq"]
        elif t == "event_record":
            events[r["event"]] = dict(clocks[r["stream"]])
        elif t == "event_wait":
            merge(clocks[r["stream"]], events.get(r["event"], {}))
        elif t in ("sync_stream", "sync_event", "sync_device"):
            if t == "sync_stream":
                done = dict(clocks[r["stream"]])
            elif t == "sync_event":
                done = dict(events.get(r["event"], {}))
            else:
                done = {}
                for c in list(clocks.values()):
                    merge(done, c)
            clocks["host"]
            for c in clocks.values():
                merge(c, done)
    return snap


def accumulations(recs, order, cfg):
    """-> list of micro-batches with an accumulation: (global micro-batch index, [(param, copy op, add op), ...])"""
    ops = [r for r in recs if r["type"] == "op"]
    h2d_streams = collections.Counter(r["stream"] for r in ops if r["kernels"] and r["kernels"][0].startswith("Memcpy HtoD"))
    only_h2d = [s for s in h2d_streams if all(r["kernels"] and r["kernels"][0].startswith("Memcpy HtoD")
                                              for r in ops if r["stream"] == s)]
    assert len(only_h2d) == 1, only_h2d
    copy_stream = only_h2d[0]
    copies = [r for r in ops if r["stream"] == copy_stream]
    pairs = []
    for c in copies:
        nxt = next(r for r in ops if r["seq"] > c["seq"] and r["stream"] != copy_stream)
        assert nxt["name"] == "aten::add_", nxt
        pairs.append((c, nxt))
    n = len(order)
    accum, steps = cfg["accum"], cfg["steps"]
    micro_with_add = list(range(accum)) + [s * accum + m for s in range(1, steps) for m in range(1, accum)]
    assert len(pairs) == n * len(micro_with_add), (len(pairs), n, len(micro_with_add))
    size = dict(model_parameters())
    out = []
    for i, m in enumerate(micro_with_add):
        group = [(order[k],) + pairs[i * n + k] for k in range(n)]
        for p, c, _ in group:  # big tensors take tens of microseconds to copy, small ones about one
            assert (c["t_end_us"] - c["t_start_us"] > 8) == (size[p] > 10000), (p, c)
        out.append((m, group))
    return out, copy_stream


class Cells:
    """A piecewise-constant labelling of the elements [0, n) of a tensor over fixed break points."""

    def __init__(self, points, n, value):
        self.points = [x for x in points if x < n] + [n]
        self.vals = [value] * (len(self.points) - 1)

    def get(self, lo, hi):
        return [v for (a, b), v in zip(zip(self.points, self.points[1:]), self.vals) if a < hi and b > lo]


def sources(group, j, snap, gap_us, copy_stream):
    """For the add of the j-th parameter of a micro-batch: [(lo, hi, {possible sources})] over [0, n_p)."""
    size = dict(model_parameters())
    p, c, a = group[j]
    n = size[p]
    segs = [[0, n, {p}]]
    reduction = a["stream"]
    for q, w, _ in group[j + 1:]:
        if snap[a["seq"]].get(copy_stream, -1) >= w["seq"]:
            kind = "before"
        elif snap[w["seq"]].get(reduction, -1) >= a["seq"]:
            kind = "after"
        elif w["t_end_us"] + gap_us <= a["t_start_us"]:
            kind = "before"
        elif w["t_start_us"] >= a["t_end_us"] + gap_us:
            kind = "after"
        else:
            kind = "race"
        if kind == "after":
            continue
        hi = min(size[q], n)
        new = []
        for x0, x1, s in segs:
            if x0 >= hi:
                new.append([x0, x1, s])
                continue
            if x1 > hi:
                new.append([hi, x1, s])
            new.append([x0, min(x1, hi), {q} if kind == "before" else s | {q}])
        segs = sorted(new)
    return segs


def solve(gap_us=GAP_US, norm_weight_first=True):
    cfg = config()
    world, accum, steps = cfg["world"], cfg["accum"], cfg["steps"]
    size = dict(model_parameters())
    parts = partition_slices(world)
    names = [n for n, _ in model_parameters()]
    kept, handed = {}, {}
    for rank in range(world):
        recs = load(rank)
        order = handling_order(cfg["bucket"], rank, world, norm_weight_first)
        acc, copy_stream = accumulations(recs, order, cfg)
        snap = happens_before(recs)
        owned = {p: (a, a + k) for p, (a, k) in parts[rank].items()}
        points = sorted({0} | set(size.values()) | {x for ab in owned.values() for x in ab})
        state = {p: Cells(points, size[p], ZERO) for p in owned}
        by_micro = dict(acc)
        for m in range(steps * accum):
            step, micro = divmod(m, accum)
            new = {}
            group = by_micro.get(m)
            for p in owned:
                cells = Cells(points, size[p], OK)
                if group is not None:
                    j = [g[0] for g in group].index(p)
                    for lo, hi, srcs in sources(group, j, snap, gap_us, copy_stream):
                        for k, (a, b) in enumerate(zip(cells.points, cells.points[1:])):
                            if a >= hi or b <= lo:
                                continue
                            mine = state[p].vals[k]
                            outs = set()
                            for q in srcs:
                                if q == p:
                                    outs.add(OK if mine in (ZERO, OK) else mine)
                                else:
                                    other = state[q].vals[state[q].points.index(a)] if q in state else None
                                    outs.add(OK if (mine == ZERO and other == ZERO) else BAD)
                            cells.vals[k] = outs.pop() if len(outs) == 1 else UNK
                new[p] = cells
            lab = {}
            for p, (a, b) in owned.items():
                vs = [v for (x0, x1), v in zip(zip(new[p].points, new[p].points[1:]), new[p].vals) if x0 < b and x1 > a]
                lab[p] = "wrong" if BAD in vs else "unknown" if UNK in vs else "correct"
            if micro < accum - 1:
                state = new
                for p in owned:
                    kept[(rank, step, micro, p)] = lab[p]
            else:
                for p in owned:
                    handed[(rank, step, p)] = lab[p]
    applied = {}
    for step in range(steps):
        for p in names:
            vs = [handed[(r, step, p)] for r in range(world) if (r, step, p) in handed]
            applied[(step, p)] = "wrong" if "wrong" in vs else "unknown" if "unknown" in vs else "correct"
    return kept, handed, applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-all")
    ap.add_argument("--gap", type=float, default=GAP_US)
    args = ap.parse_args()
    kept, handed, applied = solve(args.gap)
    if args.dump_all:
        json.dump({"kept": [list(k) + [v] for k, v in kept.items()],
                   "handed_over": [list(k) + [v] for k, v in handed.items()],
                   "applied": [list(k) + [v] for k, v in applied.items()]}, open(args.dump_all, "w"))
        return
    q = json.load(open(os.path.join(APP, "questions.json")))
    ans = {
        "source_file": "deepspeed/runtime/zero/stage_1_and_2.py",
        "function": "accumulate_gradients",
        "kept": [dict(e, value=kept.get((e["rank"], e["step"], e["micro_batch"], e["tensor"]), "unknown"))
                 for e in q["kept"]],
        "handed_over": [dict(e, value=handed.get((e["rank"], e["step"], e["tensor"]), "unknown"))
                        for e in q["handed_over"]],
        "applied": [dict(e, value=applied[(e["step"], e["tensor"])]) for e in q["applied"]],
        "explanation": "The host-to-GPU copy of the kept gradient sum into the shared scratch buffer runs on a stream "
                       "of its own; nothing makes it wait for the add of the previous parameter, which still reads "
                       "the buffer behind the averaging on the reduction stream.",
    }
    json.dump(ans, open(os.path.join(APP, "answer.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
