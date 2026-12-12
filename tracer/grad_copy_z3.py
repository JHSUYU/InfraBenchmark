"""Task 2, versions 11-13: what the reduction read for every large gradient, from the internal trace (real memory
ranges of every op; internal fields op_param / where / step).

The injected fault: __add_grad_to_ipg_bucket() copies a gradient into the bucket buffer on the reduce stream and
then drops the gradient's memory (param.grad.data = bucket slice) without an effective record_stream() (none in
version 11-12; version 13 records the gradient's own allocation stream, which PyTorch ignores): the memory goes back to
the compute stream's pool at once, while the copy may still wait on the reduce stream (behind a reduce-scatter
that waits for the other ranks). A gradient that is too large for the bucket on its own is not copied: the
reduction reads param.grad itself, and partition_grads() frees it only after record_stream() (upstream code).

gradient_reads(recs, names) -> {(step, param): entry}
    entry["copied"]   True if the gradient went through the bucket copy
    entry["read"]     the op that read the gradient for the reduction (the copy_, or for a gradient that was not
                      copied the reduce-stream op that read its memory)
    entry["labels"]   {gap: "correct" | "wrong" | "unknown"} for every gap of GAPS_US (copied gradients: did an
                      unordered write into the gradient's memory finish >= gap before the copy started; not copied:
                      "correct" - the allocator cannot hand the memory out before the reduce stream is done with it)
    entry["writer"]   the first unordered write into the memory that finished before the read started, or None
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check import find_pairs  # noqa: E402

GAPS_US = (0.0, 50.0, 500.0)
LARGE = ("fc1.weight", "fc2.weight", "attn.in_proj_weight", "tok.weight")
COPY_FN = "__add_grad_to_ipg_bucket"


def overlaps(x, y):
    return x[0] == y[0] and x[1] < y[1] + y[2] and y[1] < x[1] + x[2]


def large_names(names):
    return [n for n in names if n.endswith(LARGE)]


def backward_order(names):
    """Order in which the backward pass produces the large gradients: last block first; in a block fc2, fc1, then
    the attention's input projection; the shared embedding / output weight last."""
    out = []
    blocks = sorted({int(n.split(".")[1]) for n in names if n.startswith("blocks.")}, reverse=True)
    for b in blocks:
        out += [f"blocks.{b}.fc2.weight", f"blocks.{b}.fc1.weight", f"blocks.{b}.attn.in_proj_weight"]
    return out + ["tok.weight"]


def _label(read, writes, gap):
    lab = "correct"
    for w in writes:
        if w["t_end_us"] + gap <= read["t_start_us"]:
            return "wrong"
        if not w["t_start_us"] >= read["t_end_us"] + gap:
            lab = "unknown"
    return lab


def gradient_reads(recs, names, sizes):
    """sizes: {param: number of elements}. Returns {(step, param): entry} for the large parameters of names."""
    large = large_names(names)
    ops = [r for r in recs if r["type"] == "op"]
    pairs = find_pairs(recs)
    unordered = collections.defaultdict(list)
    for a, b, _ in pairs:
        unordered[a["seq"]].append(b)
        unordered[b["seq"]].append(a)
    copies = [r for r in ops if r["name"] == "aten::copy_" and r.get("op_param") in large
              and r.get("where") and COPY_FN in r["where"][0]]
    out = {}
    for c in copies:
        key = (c["step"], c["op_param"])
        assert key not in out, key
        ws = [w for w in unordered[c["seq"]] if any(overlaps(x, y) for x in c["reads"] for y in w.get("writes", ()))]
        writer = min((w for w in ws if w["t_end_us"] <= c["t_start_us"]), key=lambda w: w["t_end_us"], default=None)
        out[key] = {"copied": True, "read": c, "writer": writer, "writes": ws,
                    "labels": {g: _label(c, ws, g) for g in GAPS_US}}
    # gradients that were not copied: the reduce stream reads their own memory (a range of exactly their size,
    # outside the bucket buffer), in the order the backward pass produced them
    reduce_stream = {c["stream"] for c in copies}
    assert len(reduce_stream) == 1, reduce_stream
    reduce_stream = reduce_stream.pop()
    compute_stream = collections.Counter(r["stream"] for r in ops).most_common(1)[0][0]
    order = backward_order(names)
    steps = sorted({r["step"] for r in ops if r.get("step") is not None})
    for s in steps:
        missing = [p for p in order if (s, p) not in out]
        if not missing:
            continue
        own = []
        seen = set()
        last_writer = {}  # exact range -> the last op that wrote it (for a gradient: its producer)
        for r in ops:
            if r.get("step") != s:
                continue
            if r["stream"] == reduce_stream:
                # the reduction divides a gradient that was not copied in place, then the collective reads it
                for x in list(r["reads"]) + list(r.get("writes", ())):
                    rng = (x[0], x[1], x[2])
                    w = last_writer.get(rng)
                    # (a bucket buffer's last writer is the copy on the reduce stream: never taken here. Since
                    # version 12 bucket buffers come from the same pool as the gradients, so no region is excluded)
                    if w is None or w["stream"] != compute_stream or (rng, w["seq"]) in seen:
                        continue
                    if any(x[2] == 4 * sizes[p] for p in missing):
                        seen.add((rng, w["seq"]))
                        own.append((r, x))
            for w in r.get("writes", ()):
                last_writer[(w[0], w[1], w[2])] = r
        assert len(own) == len(missing), (s, len(own), missing)
        for p, (r, x) in zip(missing, own):
            assert x[2] == 4 * sizes[p], (s, p, x)
            out[(s, p)] = {"copied": False, "read": r, "writer": None, "writes": [],
                           "labels": {g: "correct" for g in GAPS_US}}
    return out
