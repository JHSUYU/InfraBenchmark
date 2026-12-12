"""Task 2 (ZeRO stage 3, gathered buffers kept and reused): what the backward pass read in place of each weight.

usage: replay_z3.py TRACE_DIR [--gap US] [--out FILE]
       replay_z3.py TRACE_DIR --validate VALIDATE_DIR [--gap US]
       (TRACE_DIR holds rankN.trace.json from join.py with the internal "saved"/"unsaved" records of
        tracer/recorder.py saved_tensor_hooks(); VALIDATE_DIR holds rankN.pt from repro/z3/train.py --validate)

In the forward pass autograd keeps, for the backward pass, tensors that share memory with a weight's gathered
values (F.linear keeps a transposed view of the weight). The library may give that memory to the gather of
another weight of the same size before the backward pass reads it. For every such saved tensor ("unsaved" record
= the backward pass takes it out, right before the operations of that backward step) the program finds the first
operation after it that reads the memory, and which operation last wrote that memory before the read:
  * writes and the read whose order the program guarantees (streams, events, waits, host synchronisation; found
    by tracer/check.py) are taken in that order;
  * a write whose order with the read is not guaranteed is decided by the measured GPU times when they lie at
    least GAP microseconds apart; otherwise the elements it wrote are undecided for that read.
read label per (step, weight): "correct" if everything read was last written by a gather of that same weight
(its values of this step), "wrong" if some part definitely holds something else, "unknown" otherwise.

Gradient label per (step, tensor), from the read labels and the structure of the model (repro/z3/model.py): the
weights read by the backward pass of a layer enter only the gradient with respect to that layer's INPUT, hence the
gradients of the parameters used before that layer in the forward pass - not the gradient of the layer's own
weight or bias, nor those of later layers.
"""
import argparse
import collections
import functools
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check import find_pairs  # noqa: E402

DEFAULT_GAP_US = 50.0
LAYERS = 6


@functools.lru_cache(maxsize=None)
def _model(init=False):
    # (Z3_MODEL_DIR: another copy of the model, for trial recordings)
    sys.path.insert(0, os.environ.get("Z3_MODEL_DIR") or
                    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repro", "z3"))
    from model import TinyLM
    return TinyLM(init=init)


@functools.lru_cache(maxsize=None)
def zero_start_blocks():
    """{block: (attention output projection starts at zero, fc2 starts at zero)} for the blocks that start with
    either at zero"""
    out = {}
    for k, b in enumerate(_model(init=True).blocks):
        z = (bool((b.attn.out_proj.weight == 0).all()), bool((b.fc2.weight == 0).all()))
        if any(z):
            out[k] = z
    return out


@functools.lru_cache(maxsize=None)
def initial_values():
    """{parameter name: its initial values, flat} (the values every gather delivers during step 0)"""
    return {n: p.detach().reshape(-1).clone() for n, p in _model(init=True).named_parameters()}


def same_initial_values(a, a0, b, b0, n):
    """do parameters a (from element a0 on) and b (from element b0 on) start with the same n values?"""
    init = initial_values()
    if a not in init or b not in init or min(a0, b0) < 0 or a0 + n > init[a].numel() or b0 + n > init[b].numel():
        return False
    return bool(torch.equal(init[a][a0:a0 + n], init[b][b0:b0 + n]))


def unchanged_since_init(name, lo, hi, step):
    """Do elements lo..hi of parameter `name` still hold their initial values at `step`? (plain SGD: a parameter
    changes exactly when its applied gradient is not zero.) Exactly zero gradients:
    - the query and key thirds of the input projection of a single-key block, at every step;
    - inside a block whose output projection (fc2) starts at zero: the parameters before it, at step 0."""
    if step == 0:
        return True
    parts = name.split(".")
    if parts[0] != "blocks":
        return False
    k, rest = int(parts[1]), ".".join(parts[2:])
    if k in single_key_blocks() and rest == "attn.in_proj_weight":
        third = initial_values()[name].numel() // 3
        if hi <= 2 * third:
            return True
    zs = zero_start_blocks()
    if step == 1 and k in zs:
        if zs[k][0] and rest in ("ln1.weight", "ln1.bias", "sink", "attn.in_proj_weight", "attn.in_proj_bias"):
            return True
        if zs[k][1] and rest in ("ln2.weight", "ln2.bias", "fc1.weight", "fc1.bias"):
            return True
    return False


def same_values(step, a, a0, b, b0, n):
    """at `step`, do parameters a (from element a0 on) and b (from element b0 on) hold the same n values?"""
    return same_initial_values(a, a0, b, b0, n) and unchanged_since_init(a, a0, a0 + n, step) and \
        unchanged_since_init(b, b0, b0 + n, step)


def first_step_filter(weight, names):
    """At step 0 the weights are the initial ones. A block whose attention output projection starts at zero passes
    exactly zero gradient into its attention: a wrong read there changes nothing, and a wrong gradient coming from
    later blocks reaches its LayerNorm 1, sink and input projection as exactly zero as well (the same for its MLP
    when fc2 starts at zero) - only its output projections see it.
    names: what a wrong read of `weight` changes at later steps -> what it changes at step 0."""
    zs = zero_start_blocks()
    k = int(weight.split(".")[1]) if weight.startswith("blocks.") else None
    if k in zs and zs[k][0] and ".attn." in weight:
        return []
    attn_in = ("ln1.weight", "ln1.bias", "sink", "attn.in_proj_weight", "attn.in_proj_bias")
    mlp_in = ("ln2.weight", "ln2.bias", "fc1.weight", "fc1.bias")
    out = []
    for n in names:
        if n.startswith("blocks."):
            j, rest = int(n.split(".")[1]), n.split(".", 2)[2]
            if j != k and j in zs and ((zs[j][0] and rest in attn_in) or (zs[j][1] and rest in mlp_in)):
                continue
        out.append(n)
    return out


def model_names():
    """parameter names of the model (repro/z3/model.py), in its order"""
    return [n for n, _ in _model().named_parameters()]


def single_key_blocks():
    """blocks whose attention lets every position see exactly one key (window 1, no sink): softmax gives 1.0
    whatever the scores are, so the gradient reaching the queries and keys is exactly zero"""
    return {k for k, b in enumerate(_model().blocks) if b.sink is None}


def param_numels():
    """{parameter name: number of elements} of the model (repro/z3/model.py)"""
    return {n: p.numel() for n, p in _model().named_parameters()}


def affected_by(weight, own=False, later=False, chunk_blind=False, window_blind=False):
    """The parameters whose gradient depends on the values the backward pass reads for `weight`.
    `weight` may name one third of an attention input projection: "...attn.in_proj_weight#q" (the rows that make
    the queries), "#k", "#v". The queries come from ln1(h) only, the keys and values from [sink, ln1(h)]: a wrong
    query third does not reach the sink.
    In a block whose attention gives every position exactly one key (single_key_blocks()), wrong query or key
    thirds change nothing at all: the attention weights are 1.0 whatever the scores, the gradient of the scores is
    exactly zero.
    own / later / chunk_blind / window_blind: WRONG ideas used by the task builder (the layer's own weight and bias
    / every parameter used after it in the forward pass are affected as well / a wrong query third reaches the
    sink / wrong query or key thirds matter in a single-key block too)."""
    if "#" in weight:
        base, part = weight.split("#")
        k = int(base.split(".")[1])
        if part in "qk" and k in single_key_blocks() and not window_blind:
            return list(dict.fromkeys(affected_by(base, own, later)[:0] + _own_only(base, own)))
        out = affected_by(base, own, later)
        if part == "q" and not chunk_blind:
            out = [n for n in out if n != base[:-len("attn.in_proj_weight")] + "sink"]
        return out
    names = model_names()
    if own or later:
        out = affected_by(weight)
        if weight != "tok.weight":
            if own:
                bias = weight[:-len("weight")] + "bias"  # fc1.weight -> fc1.bias, in_proj_weight -> in_proj_bias
                out += [weight, bias]
            if later:
                k = int(weight.split(".")[1])
                out += [n for n in names if (n.startswith("blocks.") and int(n.split(".")[1]) > k) or
                        n in ("ln_f.weight", "ln_f.bias", "tok.weight")]
        return list(dict.fromkeys(out))
    before_block = lambda k: ["tok.weight", "pos"] + [n for n in names if n.startswith("blocks.") and  # noqa: E731
                                                       int(n.split(".")[1]) < k]
    if weight == "tok.weight":  # output projection: everything before it, and the embedding part of tok.weight
        return [n for n in names if n not in ("out_bias", )]
    if not weight.endswith(("attn.in_proj_weight", "attn.out_proj.weight", "fc1.weight", "fc2.weight")):
        # only reached by the WRONG ideas of the task builder (LayerNorm parameters): everything used before it
        return names[:names.index(weight)]
    k = int(weight.split(".")[1])
    b = f"blocks.{k}."
    # (the queries come from ln1(h), the keys and values from [sink, ln1(h)])
    within = {
        "attn.in_proj_weight": ["sink", "ln1.weight", "ln1.bias"],
        "attn.out_proj.weight": ["sink", "ln1.weight", "ln1.bias", "attn.in_proj_weight", "attn.in_proj_bias"],
        "fc1.weight": ["sink", "ln1.weight", "ln1.bias", "attn.in_proj_weight", "attn.in_proj_bias",
                       "attn.out_proj.weight", "attn.out_proj.bias", "ln2.weight", "ln2.bias"],
        "fc2.weight": ["sink", "ln1.weight", "ln1.bias", "attn.in_proj_weight", "attn.in_proj_bias",
                       "attn.out_proj.weight", "attn.out_proj.bias", "ln2.weight", "ln2.bias", "fc1.weight",
                       "fc1.bias"],
    }[weight[len(b):]]
    return before_block(k) + [b + x for x in within if b + x in names]


def _own_only(weight, own):
    """(WRONG idea own_affected) the layer's own weight and bias"""
    return [weight, weight[:-len("weight")] + "bias"] if own else []


def overlaps(a, b):
    return a[0] == b[0] and a[1] < b[1] + b[2] and b[1] < a[1] + a[2]


def replay_rank(records, gap_us=DEFAULT_GAP_US, self_harmless=True, stale_view=(), fresh_view=(), same_size_only=False,
                copy_equal=True):
    """-> {step: {weight: {"label", "reads": [...]}}}, counters
    self_harmless=False: a WRONG idea used by the task builder (a later gather of the same weight into the memory
    the saved tensor uses counts as damage, as if it brought other values).
    stale_view: a WRONG idea used by the task builder (weights whose names end with one of these were read, by the
    backward pass, from the memory they had in the forward pass - as if every linear layer kept a view of it).
    fresh_view: a WRONG idea used by the task builder (weights whose names end with one of these are read, by the
    backward pass, from their current values - as if the attention layer kept the parameter itself).
    same_size_only: a WRONG idea used by the task builder (a kept buffer only goes to a parameter of its own size:
    gathers of parameters of another size are taken not to touch the memory).
    copy_equal: a write that puts into the memory read exactly the values that were there (another parameter that
    starts as a copy, while neither has changed: see same_values) changes nothing. False: a WRONG idea used by the
    task builder."""
    sizes = param_numels() if same_size_only else {}
    saved_at = {r["tag"]: r["seq"] for r in records if r["type"] == "saved"}
    # which third of an attention input projection a saved view is (q, k, v: three views in a row, in this order
    # in memory)
    chunk_of, groups = {}, collections.defaultdict(list)
    for r in records:
        if r["type"] == "saved" and r["param"].endswith("attn.in_proj_weight") and r.get("range"):
            groups[(r.get("step"), r["param"])].append(r)
    for g in groups.values():
        g.sort(key=lambda r: r["seq"])
        assert len(g) % 3 == 0, [(r["param"], r["step"]) for r in g]
        for i in range(0, len(g), 3):
            trip = sorted(g[i:i + 3], key=lambda r: (r["range"][0], r["range"][1]))
            assert len({r["range"][0] for r in trip}) == 1 and \
                trip[1]["range"][1] - trip[0]["range"][1] == trip[0]["range"][2] == trip[2]["range"][1] - trip[1]["range"][1], trip
            for c, r in enumerate(trip):
                chunk_of[r["tag"]] = "qkv"[c]
    pairs = find_pairs(records)
    unordered = collections.defaultdict(set)
    for a, b, f in pairs:
        unordered[a["seq"]].add(b["seq"])
        unordered[b["seq"]].add(a["seq"])
    ops = [r for r in records if r["type"] == "op"]
    writers_of = collections.defaultdict(list)  # region -> ops writing it
    for r in ops:
        for w in r["writes"]:
            writers_of[w[0]].append(r)
    by_seq = {r["seq"]: r for r in records}
    out = collections.defaultdict(dict)
    stats = collections.Counter()
    saved_range = {r["tag"]: r.get("range") for r in records if r["type"] == "saved"}
    for u in records:
        if u["type"] != "unsaved" or not u.get("range"):
            continue
        if u["param"].endswith("bias"):  # kept by some layers, never read by a backward step of this model
            stats["bias_not_read"] += 1
            continue
        key = u["param"] + ("#" + chunk_of[u["tag"]] if u["tag"] in chunk_of else "")
        if fresh_view and u["param"].endswith(tuple(fresh_view)):
            # WRONG idea used by the task builder: read from the parameter's current (re-gathered) values
            e = out[u["step"]].setdefault(key, {"label": None, "reads": []})
            e["reads"].append({"unsaved_seq": u["seq"], "label": "correct", "writers": []})
            labs = {r["label"] for r in e["reads"]}
            e["label"] = "wrong" if "wrong" in labs else "unknown" if "unknown" in labs else "correct"
            continue
        rng = u["range"]
        # the backward operation that reads it: the first op after the record that reads that memory
        b = next((r for r in ops if r["seq"] > u["seq"] and any(overlaps(x, rng) for x in r["reads"])), None)
        if b is None or b["seq"] - u["seq"] > 400:
            stats["saved_tensor_not_read_by_a_gpu_op"] += 1
            continue
        if u["param"].endswith(tuple(stale_view)) and stale_view and saved_range.get(u["tag"]):
            # WRONG idea used by the task builder: this layer reads the memory the weight had in the forward pass
            rng = saved_range[u["tag"]]
        lo, hi = rng[1], rng[1] + rng[2]
        segs = [[lo, hi, None]]  # [start, end, candidate writer params (set) or None = not written]
        before = []
        for w in writers_of[rng[0]]:
            if w["seq"] == b["seq"]:
                continue
            for x in w["writes"]:
                if not overlaps(x, rng):
                    continue
                if w["seq"] in unordered[b["seq"]]:
                    if w["t_end_us"] + gap_us <= b["t_start_us"]:
                        kind = "before"
                    elif w["t_start_us"] >= b["t_end_us"] + gap_us:
                        kind = "after"
                    else:
                        kind = "race"
                else:
                    kind = "before" if w["seq"] < b["seq"] else "after"
                stats[kind] += 1
                if kind != "after":
                    before.append((w, x, kind))
        # writes before the read, in their own order (writes to the same memory that are unordered among
        # themselves and close in time make their order undecided: both are kept as candidates)
        before.sort(key=lambda t: (t[0]["t_start_us"], t[0]["seq"]))
        prev = None
        for w, x, kind in before:
            who = w.get("op_param", "?" + w["name"])
            if same_size_only and sizes.get(who, sizes[u["param"]]) != sizes[u["param"]]:
                continue
            if copy_equal and who != u["param"] and x[2] % 4 == 0 and \
                    x[2] // 4 == initial_values().get(who, torch.empty(0)).numel():
                # the part of the read range this write covers: element offsets in the writer and in the parameter
                # the read belongs to (the read range is third `chunk` of it)
                a0, a1 = max(lo, x[1]), min(hi, x[1] + x[2])
                c = "qkv".index(chunk_of[u["tag"]]) if u["tag"] in chunk_of else 0
                p0 = lo - c * rng[2]
                if a1 > a0 and same_values(u["step"], who, (a0 - x[1]) // 4, u["param"], (a0 - p0) // 4,
                                              (a1 - a0) // 4):
                    who = u["param"]
            if not self_harmless and who == u["param"] and w["seq"] > saved_at.get(u["tag"], 1 << 60):
                who = "regather:" + who
            race = kind == "race"
            if prev is not None and prev["seq"] in unordered[w["seq"]] and \
                    not (prev["t_end_us"] + gap_us <= w["t_start_us"]):
                race = True
                stats["writers_unordered_among_themselves"] += 1
            w0, w1 = max(lo, x[1]), min(hi, x[1] + x[2])
            new = []
            for s0, s1, c in segs:
                if s1 <= w0 or s0 >= w1:
                    new.append([s0, s1, c])
                    continue
                if s0 < w0:
                    new.append([s0, w0, c])
                new.append([max(s0, w0), min(s1, w1), ({who} | (c or set())) if race else {who}])
                if s1 > w1:
                    new.append([w1, s1, c])
            segs = new
            prev = w
        p = u["param"]
        if any(c is None for _, _, c in segs):
            label = "unknown"
            stats["read_memory_never_written_in_trace"] += 1
        elif any(p not in c for _, _, c in segs):
            label = "wrong"
        elif all(c == {p} for _, _, c in segs):
            label = "correct"
        else:
            label = "unknown"
        step = u["step"]
        e = out[step].setdefault(key, {"label": None, "reads": []})
        e["reads"].append({"unsaved_seq": u["seq"], "read_seq": b["seq"], "label": label,
                           "writers": sorted({x for _, _, c in segs for x in (c or ())})})
        labs = {r["label"] for r in e["reads"]}
        e["label"] = "wrong" if "wrong" in labs else "unknown" if "unknown" in labs else "correct"
        stats["reads_" + label] += 1
    return dict(out), stats


def grad_labels(reads, names=None, own=False, later=False, chunk_blind=False, window_blind=False, step=None,
                zero_start_blind=False):
    """{weight (or third of an attention input projection): read label} of one rank and step
    -> {tensor: gradient label}
    step: the step (0 = the first, with the initial weights: see first_step_filter). Must be given.
    zero_start_blind: a WRONG idea used by the task builder (blocks that start as the identity are like the others
    at step 0)."""
    assert step is not None
    names = names or model_names()
    lab = {n: "correct" for n in names}
    for w, r in reads.items():
        if r == "correct":
            continue
        hit = affected_by(w, own, later, chunk_blind, window_blind)
        if step == 0 and not zero_start_blind:
            hit = first_step_filter(w, hit)
        for n in hit:
            if r == "wrong" or lab[n] != "wrong":
                lab[n] = r if lab[n] != "wrong" else "wrong"
    return lab


def load_dir(trace_dir, gap_us=DEFAULT_GAP_US):
    per_rank = {}
    for path in sorted(glob.glob(os.path.join(trace_dir, "rank*.trace.json"))):
        rank = int(os.path.basename(path)[4:].split(".")[0])
        per_rank[rank] = replay_rank(json.load(open(path))["records"], gap_us)
    return per_rank


def reference_grads(vdir, world, steps):
    """Gradients each rank should have computed: plain PyTorch on the CPU with the weights each step started
    with (put together from the ranks' parts) and the rank's data (as repro/z3/train.py makes it)."""
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "repro", "z3"))
    from model import TinyLM
    data = {r: torch.load(os.path.join(vdir, f"rank{r}.pt")) for r in range(world)}
    model = TinyLM()
    shapes = {n: p.shape for n, p in model.named_parameters()}
    out = {}
    for s in range(steps):
        with torch.no_grad():
            for n, p in model.named_parameters():
                flat = torch.cat([data[r]["weights"][s][n].reshape(-1) for r in range(world)])
                p.copy_(flat[:p.numel()].view(shapes[n]))
        for r in range(world):
            g = torch.Generator().manual_seed(1000 + r)
            perm = torch.randperm(model.vocab, generator=torch.Generator().manual_seed(7))
            seq = torch.empty(steps, 8, model.context + 1, dtype=torch.long)
            seq[:, :, 0] = torch.randint(model.vocab, (steps, 8), generator=g)
            for t in range(model.context):
                seq[:, :, t + 1] = perm[seq[:, :, t]]
            model.zero_grad()
            model(seq[s, :, :-1], seq[s, :, 1:]).backward()
            out[(r, s)] = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    return out, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--gap", type=float, default=DEFAULT_GAP_US)
    ap.add_argument("--out")
    ap.add_argument("--validate")
    ap.add_argument("--tol", type=float, default=1e-5)  # rounding: <= 2e-6 seen; damage: >= 4.4e-4 seen (runs/z3j)
    args = ap.parse_args()
    per_rank = load_dir(args.trace_dir, args.gap)
    for rank, (rep, stats) in sorted(per_rank.items()):
        c = collections.Counter((p, e["label"]) for s in rep for p, e in rep[s].items())
        print(f"rank {rank}: {dict(stats)}")
        print("   read labels:", dict(collections.Counter(e["label"] for s in rep for e in rep[s].values())),
              " wrong ones:", sorted({(s, p) for s in rep for p, e in rep[s].items() if e["label"] == "wrong"})[:12])
    if args.out:
        json.dump({str(r): {str(s): v for s, v in rep.items()} for r, (rep, _) in per_rank.items()},
                  open(args.out, "w"), indent=0)
    if args.validate:
        world = len(per_rank)
        steps = max(s for r in per_rank for s in per_rank[r][0]) + 1
        ref, data = reference_grads(args.validate, world, steps)
        report, details = collections.Counter(), []
        for r in range(world):
            rep = per_rank[r][0]
            for s in range(steps):
                gold = grad_labels({p: e["label"] for p, e in rep.get(s, {}).items()}, step=s)
                for n, g in ref[(r, s)].items():
                    actual = data[r]["local"][s][n]
                    diff = (actual - g).abs().max().item()
                    scale = max(g.abs().max().item(), 1e-12)
                    truth = "correct" if diff <= args.tol * scale else "wrong"
                    report[f"gold_{gold[n]}_truth_{truth}"] += 1
                    if gold[n] != "unknown" and gold[n] != truth:
                        details.append([r, s, n, gold[n], truth, diff / scale])
        print("validation:", dict(report))
        for d in details[:30]:
            print("  mismatch", d)
        rel = sorted(x[-1] for x in details)
        print("  (relative differences of the mismatches:", rel[:5], rel[-5:], ")")


if __name__ == "__main__":
    main()
