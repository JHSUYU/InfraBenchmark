"""Replay what happened to the gradient buffers, element by element.

usage: replay.py TRACE_DIR [--out FILE] [--quiet]
       replay.py TRACE_DIR --validate VALIDATE_DIR
       (TRACE_DIR holds rankN.trace.json, the internal traces from join.py;
        VALIDATE_DIR holds rankN.pt written by  train.py --validate)

For one rank and one training step the program walks through every recorded GPU
operation of DeepSpeed's gradient reduction, in the order in which the GPU
really executed them, and keeps for every element of every buffer involved a
label saying what it holds:

    grad(P, i, s)     element i of this rank's gradient of parameter P, divided
                      s times by the number of ranks
    result(k, i, s)   element i of the output of the k-th all_reduce of the step,
                      divided s further times
    init              never written since allocation
    foreign           written by an operation that has nothing to do with the
                      gradient reduction (the memory was handed out again)
    unknown           cannot be decided from the recording (see below)

Operations and what they do to the labels (the buffers and byte ranges each one
touches are taken from the recording, not assumed):
    fill              copy of a parameter's gradient into the bucket buffer
                      (the recorder noted which parameter)      -> grad(P, i, 0)
    aten::div_        in place                                  -> s + 1
    aten::cat         gathers slices of the bucket into a new buffer -> copied labels
    nccl::all_reduce  in place on its buffer; what the buffer held just before
                      is this rank's contribution               -> result(k, i, 0)
    aten::copy_       results copied back / gradients copied to the partition
                      buffer                                    -> copied labels
    aten::empty       allocation                                -> init
    anything else     that writes this memory after the reduction has started
                      to use it                                 -> foreign
Buffers are identified by memory region and offset (see recorder.save), so an
operation that writes memory which a freed gradient buffer used to occupy is
seen as a write to that buffer.

Unknown. Two operations whose order is not guaranteed by the program (found by
tracer/check.py from streams, events and waits) and whose executions lie closer
than `gap_us` microseconds together or overlap in time are treated as
simultaneous: what one reads from elements the other writes is unknown, and
elements both write are unknown afterwards. All other operations have a
definite order in the recording and are replayed in that order.

Result per parameter tensor T of the step ("what did this rank hand over for T"):
    intact      every element of T that went into an all_reduce was grad(T, i, 1)
                - exactly what a correct run hands over
    corrupted   at least one element was definitely something else
    unknown     otherwise (no element definitely wrong, at least one unknown)

--validate evaluates the labels with real numbers. A separate run saved, per
rank and step, the gradients the rank computed and what its gradient storage
held after backward. From the saved gradients and the labels the program
predicts that storage, element by element (result(k, .) = sum over ranks of the
value of what each rank contributed), and compares with what the GPUs produced.
Elements whose prediction involves an unknown are not compared.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check import find_pairs  # noqa: E402

FILL_FN = "reduce_independent_p_g_buckets_and_remove_grads"
UNKNOWN, INIT, GRAD, RESULT, FOREIGN = 0, 1, 2, 3, 4
ELEM = 4  # bytes per element (float32)
DEFAULT_GAP_US = 50.0


def _fn(frame):
    return frame.rsplit(":", 1)[-1]


class Labels:
    """Per-element labels of one buffer (or of a slice copied out of one)."""

    def __init__(self, n):
        self.kind = np.zeros(n, np.int8)
        self.a = np.full(n, -1, np.int32)
        self.off = np.full(n, -1, np.int32)
        self.sc = np.zeros(n, np.int8)

    def __len__(self):
        return len(self.kind)

    def cut(self, lo, hi):
        out = Labels(0)
        out.kind, out.a, out.off, out.sc = (x[lo:hi].copy() for x in (self.kind, self.a, self.off, self.sc))
        return out

    def put(self, lo, src):
        hi = lo + len(src)
        self.kind[lo:hi], self.a[lo:hi], self.off[lo:hi], self.sc[lo:hi] = src.kind, src.a, src.off, src.sc

    def set(self, lo, hi, kind, a=-1, off0=None, sc=0):
        self.kind[lo:hi], self.a[lo:hi], self.sc[lo:hi] = kind, a, sc
        self.off[lo:hi] = -1 if off0 is None else np.arange(off0, off0 + hi - lo, dtype=np.int32)

    @staticmethod
    def concat(parts):
        out = Labels(0)
        for f in ("kind", "a", "off", "sc"):
            setattr(out, f, np.concatenate([getattr(p, f) for p in parts]))
        return out


def _intersections(xs, ys):
    for b1, lo1, hi1 in xs:
        for b2, lo2, hi2 in ys:
            if b1 == b2 and lo1 < hi2 and lo2 < hi1:
                yield b1, max(lo1, lo2), min(hi1, hi2)


def replay_step(ops, unordered, gap_us):
    """ops: all op records of one step of one rank. -> dict (see end of function)."""

    def kind_of(r):
        fn = _fn(r["where"][0]) if r["where"] else None
        if r["name"] == "aten::empty" and fn in ("backward", "copy_grads_in_partition") \
                and "stage_1_and_2.py" in r["where"][0]:
            return "empty"  # allocation of a bucket buffer / of the partition buffer
        if r["name"] == "aten::copy_" and fn == FILL_FN and r.get("fill_param"):
            return "fill"
        if r["name"] == "aten::div_" and fn == "average_tensor":
            return "div"
        if r["name"] == "aten::cat" and fn == "allreduce_bucket":
            return "cat"
        if r["name"] == "nccl::all_reduce" and any(_fn(f) == "allreduce_bucket" for f in r["where"]):
            return "allreduce"  # (the optimizer also all_reduces a gradient norm in step(); that is not this)
        if r["name"] == "aten::copy_" and fn == "allreduce_and_copy_with_multiple_ranks":
            return "copy_back"
        if r["name"] == "aten::copy_" and fn == "copy_grads_in_partition":
            return "copy_store"
        return None

    rel = [(r, kind_of(r)) for r in ops]
    rel = [(r, k) for r, k in rel if k]
    if not any(k == "fill" or k == "div" for _, k in rel):
        return None
    last_seq = max(r["seq"] for r, _ in rel)

    def raw_accesses(r, k):
        """(reads, writes) as [region, byte offset, byte length]. In-place operations read what they write."""
        if k in ("div", "allreduce"):
            return r["writes"], r["writes"]
        if k in ("cat", "copy_back", "copy_store"):
            return r["reads"], r["writes"]
        return [], r["writes"]  # fill: the source is the parameter's private gradient storage

    # ---- which memory is involved: per region, the span the reduction touches (in elements)
    span = {}
    for r, k in rel:
        for x in raw_accesses(r, k)[0] + raw_accesses(r, k)[1]:
            assert x[1] % ELEM == 0 and x[2] % ELEM == 0, (r["name"], x)
            lo, hi = x[1] // ELEM, (x[1] + x[2]) // ELEM
            cur = span.get(x[0])
            span[x[0]] = (lo, hi) if cur is None else (min(cur[0], lo), max(cur[1], hi))
    state = {b: Labels(hi - lo) for b, (lo, hi) in span.items()}

    def rng(x):
        """[region, byte offset, byte length] -> (region, lo, hi) in elements relative to the tracked span,
        clipped to it; None if outside."""
        if x[0] not in span:
            return None
        base, top = span[x[0]]
        lo, hi = max(x[1] // ELEM, base), min(-(-(x[1] + x[2]) // ELEM), top)
        return (x[0], lo - base, hi - base) if lo < hi else None

    acc = {r["seq"]: tuple([rng(x) for x in part] for part in raw_accesses(r, k)) for r, k in rel}
    by_seq = {r["seq"]: r for r, _ in rel}
    kinds = {r["seq"]: k for r, k in rel}

    # ---- other operations of the step that write this memory ("foreign" writers).
    # Not counted: an operation that wrote the memory before the reduction touched those bytes for the
    # first time, in guaranteed order. That is either a previous occupant of the memory or the operation
    # that produced the data (e.g. the aten::mm that computed the gradient of a parameter larger than
    # the bucket, which is then reduced in its own storage).
    unordered_with = collections.defaultdict(set)
    for a, b_ in unordered:
        unordered_with[a].add(b_)
        unordered_with[b_].add(a)
    foreign = collections.Counter()
    for r in ops:
        if r["seq"] in by_seq or r["seq"] > last_seq:
            continue
        ws = [w for w in (rng(x) for x in r["writes"]) if w is not None]
        if not ws:
            continue
        hit = False
        for seq2, (rd2, wr2) in list(acc.items()):
            if kinds[seq2] == "foreign":
                continue
            if any(True for _ in _intersections(ws, rd2 + wr2)) and (seq2 < r["seq"] or seq2 in unordered_with[r["seq"]]):
                hit = True
                break
        if hit:
            acc[r["seq"]] = ([], ws)
            by_seq[r["seq"]] = r
            kinds[r["seq"]] = "foreign"
            foreign[r["name"]] += 1
    rel = [(by_seq[q], kinds[q]) for q in by_seq]

    # ---- simultaneous pairs
    poison_read = collections.defaultdict(list)
    poison_write = collections.defaultdict(list)
    n_simultaneous = 0
    for sa, sb in unordered:
        if sa in by_seq and sb in by_seq:
            a, b = by_seq[sa], by_seq[sb]
            if a["t_start_us"] < b["t_end_us"] + gap_us and b["t_start_us"] < a["t_end_us"] + gap_us:
                (ra, wa), (rb, wb) = acc[sa], acc[sb]
                hit = False
                for x in _intersections(wa, rb):
                    poison_read[sb].append(x)
                    hit = True
                for x in _intersections(wb, ra):
                    poison_read[sa].append(x)
                    hit = True
                for x in _intersections(wa, wb):
                    poison_write[sa].append(x)
                    poison_write[sb].append(x)
                    hit = True
                n_simultaneous += hit

    def read(seq, x):
        b, lo, hi = x
        out = state[b].cut(lo, hi)
        for pb, plo, phi in poison_read[seq] + poison_write[seq]:
            if pb == b and plo < hi and lo < phi:
                out.kind[max(plo, lo) - lo:min(phi, hi) - lo] = UNKNOWN
        return out

    def finish_write(seq):
        for pb, plo, phi in poison_write[seq]:
            state[pb].kind[plo:phi] = UNKNOWN

    params, pidx = [], {}

    def pid(name):
        if name not in pidx:
            pidx[name] = len(params)
            params.append(name)
        return pidx[name]

    home = {}  # parameter -> (region, lo, hi): where its gradient sits when its bucket is reduced
    stored = {}  # parameter -> (region, lo, hi) in the partition buffer
    reductions = []
    origin = {}  # region written by cat -> {lo: (origin region per element, origin index per element)}

    # A parameter larger than the bucket is not copied anywhere: it is reduced in its own gradient
    # storage. That storage holds the gradient from the start (before any foreign writer).
    # If the storage is memory that an earlier bucket of the step occupied, the operations that
    # produce the gradient show up as "foreign" writers of that memory: a foreign write into the
    # storage that was issued before the parameter's hand-off is the gradient being produced.
    filled = {r["fill_param"] for r, k in rel if k == "fill"}
    own_div = {}  # parameter reduced in its own storage -> seq of its div
    for r, k in sorted(rel, key=lambda x: x[0]["seq"]):
        if k == "div" and len(r["bucket_params"]) == 1 and r["bucket_params"][0] not in filled \
                and r["bucket_params"][0] not in home:
            name = r["bucket_params"][0]
            (b, lo, hi), = acc[r["seq"]][1]
            state[b].set(lo, hi, GRAD, pid(name), 0, 0)
            home[name] = (b, lo, hi)
            own_div[name] = r["seq"]

    for r, k in sorted(rel, key=lambda x: (x[0]["t_start_us"], x[0]["seq"])):
        seq = r["seq"]
        rd, wr = acc[seq]
        if k == "empty":
            for b, lo, hi in wr:
                state[b].set(lo, hi, INIT)
        elif k == "foreign":
            for b, lo, hi in wr:
                state[b].set(lo, hi, FOREIGN)
                for name, dseq in own_div.items():
                    hb, hlo, hhi = home[name]
                    if hb == b and seq < dseq and max(lo, hlo) < min(hi, hhi):
                        x, y = max(lo, hlo), min(hi, hhi)
                        state[b].set(x, y, GRAD, pid(name), x - hlo, 0)
        elif k == "fill":
            (b, lo, hi), = wr
            name = r["fill_param"]
            state[b].set(lo, hi, GRAD, pid(name), 0, 0)
            assert name not in home, ("parameter filled twice in a step", name)
            home[name] = (b, lo, hi)
        elif k == "div":
            (b, lo, hi), = wr
            cur = read(seq, (b, lo, hi))
            cur.sc += 1
            state[b].put(lo, cur)
        elif k == "cat":
            (b, lo, hi), = wr
            cat = Labels.concat([read(seq, x) for x in rd])
            assert len(cat) == hi - lo, (r, len(cat))
            state[b].put(lo, cat)
            origin.setdefault(b, {})[lo] = (np.concatenate([np.full(x[2] - x[1], x[0], np.int64) for x in rd]),
                                            np.concatenate([np.arange(x[1], x[2], dtype=np.int64) for x in rd]))
        elif k == "allreduce":
            (b, lo, hi), = wr
            contrib = read(seq, (b, lo, hi))
            if lo in origin.get(b, {}) and len(origin[b][lo][0]) == hi - lo:
                ob, oi = origin[b].pop(lo)  # the buffer made by the cat just before
            else:
                ob, oi = np.full(hi - lo, b, np.int64), np.arange(lo, hi, dtype=np.int64)
            reductions.append({"seq": seq, "params": r["bucket_params"], "contrib": contrib, "origin_buf": ob,
                               "origin_idx": oi})
            state[b].set(lo, hi, RESULT, len(reductions) - 1, 0, 0)
        elif k in ("copy_back", "copy_store"):
            (b, lo, hi), = wr
            src, = rd
            cur = read(seq, src)
            assert len(cur) == hi - lo, r
            state[b].put(lo, cur)
            if k == "copy_store":
                owner = [p for p in r["bucket_params"] if home.get(p) == src]
                assert len(owner) == 1, (r["bucket_params"], src)
                stored[owner[0]] = (b, lo, hi)
        finish_write(seq)

    return {"params": params, "home": home, "stored": stored, "reductions": reductions, "state": state,
            "own_memory": sorted(set(home) - filled),  # parameters reduced in their own gradient memory
            "foreign_writers": dict(foreign), "simultaneous_pairs": n_simultaneous}


def handed_over(rep, name):
    """Labels of what went into the all_reduce(s) for parameter `name`, element by element."""
    b, lo, hi = rep["home"][name]
    out = Labels(hi - lo)
    seen = np.zeros(hi - lo, bool)
    for red in rep["reductions"]:
        if name not in red["params"]:
            continue
        m = (red["origin_buf"] == b) & (red["origin_idx"] >= lo) & (red["origin_idx"] < hi)
        idx = red["origin_idx"][m] - lo
        assert not seen[idx].any(), ("element reduced twice", name)
        seen[idx] = True
        for f in ("kind", "a", "off", "sc"):
            getattr(out, f)[idx] = getattr(red["contrib"], f)[m]
    assert seen.all(), ("not every element of the parameter went into an all_reduce", name, int(seen.sum()), hi - lo)
    return out


def classify(rep):
    """-> {parameter: {"state": intact|corrupted|unknown, ...}}"""
    out = {}
    for name in rep["home"]:
        lab = handed_over(rep, name)
        n = len(lab)
        own = (lab.kind == GRAD) & (lab.a == rep["params"].index(name)) & (lab.off == np.arange(n)) & (lab.sc == 1)
        unk = lab.kind == UNKNOWN
        wrong = ~own & ~unk
        state = "corrupted" if wrong.any() else "unknown" if unk.any() else "intact"
        other = lab.kind == GRAD
        other &= ~((lab.a == rep["params"].index(name)) & (lab.off == np.arange(n)))
        out[name] = {
            "state": state,
            "elements": n,
            "own": int(own.sum()),
            "unknown": int(unk.sum()),
            "other_gradient": int((wrong & other).sum()),
            "own_gradient_wrong_scale": int((wrong & (lab.kind == GRAD) & ~other).sum()),
            "earlier_result": int((wrong & (lab.kind == RESULT)).sum()),
            "never_written": int((wrong & (lab.kind == INIT)).sum()),
            "unrelated_data": int((wrong & (lab.kind == FOREIGN)).sum()),
        }
    return out


def partition_slices(order_sizes, world):
    """Which elements of which parameter each rank owns (and applies to the weights).

    order_sizes: [(name, number of elements)] in model.parameters() order. The optimizer cuts the flat
    list (padded to a multiple of 2 * world) into `world` equal partitions.
    -> {rank: {name: (first element, number of elements)}}"""
    total = sum(n for _, n in order_sizes)
    total += (-total) % (2 * world)
    psize = total // world
    out = {r: {} for r in range(world)}
    cur = 0
    for name, n in order_sizes:
        for r in range(world):
            lo, hi = max(cur, r * psize), min(cur + n, (r + 1) * psize)
            if lo < hi:
                out[r][name] = (lo - cur, hi - lo)
        cur += n
    return out


def applied(reps, slices):
    """The averaged gradient that is finally applied to the weights, per parameter, for ONE step.

    reps: {rank: replay of that step}; slices: partition_slices(). Every rank keeps, for the elements it
    owns, what it copied out of the bucket after the all_reduce. An element is
        correct   it holds the result of the all_reduce to which EVERY rank contributed its own gradient
                  of exactly this element, divided exactly once
        unknown   not provably wrong, but something about it is unknown
        wrong     anything else
    -> {parameter: {"state": correct|wrong|unknown, "elements", "correct", "wrong", "unknown"}}"""
    ranks = sorted(reps)
    n_red = len(reps[ranks[0]]["reductions"])
    assert all(len(reps[q]["reductions"]) == n_red for q in ranks), "ranks disagree on the number of all_reduce calls"
    out = {}
    for r in ranks:
        rep_r = reps[r]
        for name, (first, n) in slices[r].items():
            b, lo, hi = rep_r["stored"][name]
            assert first + n <= hi - lo, (name, first, n, hi - lo)
            lab = rep_r["state"][b].cut(lo + first, lo + first + n)
            elem = first + np.arange(n)  # index inside the parameter
            is_res = (lab.kind == RESULT) & (lab.sc == 0)
            ok = np.zeros(n, bool)
            unk = lab.kind == UNKNOWN
            for k in np.unique(lab.a[is_res]):
                m = is_res & (lab.a == k)
                idx = lab.off[m]
                all_own = np.ones(len(idx), bool)
                some_unknown = np.zeros(len(idx), bool)
                some_wrong = np.zeros(len(idx), bool)
                for q in ranks:
                    c = reps[q]["reductions"][k]["contrib"]
                    pid = reps[q]["params"].index(name) if name in reps[q]["params"] else -2
                    own = (c.kind[idx] == GRAD) & (c.a[idx] == pid) & (c.off[idx] == elem[m]) & (c.sc[idx] == 1)
                    u = c.kind[idx] == UNKNOWN
                    all_own &= own
                    some_unknown |= u
                    some_wrong |= ~own & ~u
                ok[m] = all_own
                unk[m] = some_unknown & ~some_wrong
            wrong = ~ok & ~unk
            o = out.setdefault(name, {"elements": 0, "correct": 0, "wrong": 0, "unknown": 0})
            o["elements"] += n
            o["correct"] += int(ok.sum())
            o["wrong"] += int(wrong.sum())
            o["unknown"] += int(unk.sum())
            o.setdefault("_masks", []).append((r, first, ok, wrong))
            # What this rank kept for its part, apart from what went INTO the all_reduce: is it the output of
            # the all_reduce of exactly these elements?
            hb, hlo, _ = rep_r["home"][name]
            right = np.zeros(n, bool)
            for k in np.unique(lab.a[is_res]):
                m = is_res & (lab.a == k)
                red = rep_r["reductions"][k]
                # (the same place of the same buffer is also used by the bucket before last: the all_reduce
                # must be the one of this parameter)
                if name in red["params"]:
                    right[m] = (red["origin_buf"][lab.off[m]] == hb) & (red["origin_idx"][lab.off[m]] == hlo + elem[m])
            kept_unknown = lab.kind == UNKNOWN
            o.setdefault("kept", {})[r] = ("other" if (~right & ~kept_unknown).any() else
                                           "unknown" if kept_unknown.any() else "result")
    for name, o in out.items():
        o["state"] = "wrong" if o["wrong"] else "unknown" if o["unknown"] else "correct"
    return out


def replay_rank(trace, gap_us=DEFAULT_GAP_US):
    """-> {step: replay dict}"""
    records = trace["records"]
    unordered = [(a["seq"], b["seq"]) for a, b, _ in find_pairs(records)]
    steps = collections.defaultdict(list)
    for r in records:
        if r["type"] == "op":
            steps[r["step"]].append(r)
    out = {}
    for step, ops in sorted(steps.items()):
        rep = replay_step(ops, unordered, gap_us)
        if rep is not None:
            out[step] = rep
    return out


def load_dir(trace_dir, gap_us=DEFAULT_GAP_US):
    out = {}
    for path in sorted(glob.glob(os.path.join(trace_dir, "rank*.trace.json"))):
        rank = int(re.search(r"rank(\d+)\.trace\.json$", path).group(1))
        out[rank] = replay_rank(json.load(open(path)), gap_us)
    return out


# ------------------------------------------------------------------ numbers
def _values(lab, params, local, results, world):
    out = np.full(len(lab), np.nan, np.float64)
    for p in np.unique(lab.a[lab.kind == GRAD]):
        m = (lab.kind == GRAD) & (lab.a == p)
        out[m] = local[params[p]][lab.off[m]]
    for k in np.unique(lab.a[lab.kind == RESULT]):
        m = (lab.kind == RESULT) & (lab.a == k)
        out[m] = results[k][lab.off[m]]
    return out / np.power(float(world), lab.sc)


def validate(per_rank, validate_dir, tol=1e-5):
    import torch
    ranks = sorted(per_rank)
    world = len(ranks)
    dumps = {r: torch.load(os.path.join(validate_dir, f"rank{r}.pt")) for r in ranks}
    tot = collections.Counter()
    split = collections.Counter()  # the same counters for parameters that are reduced in their own memory
    worst = 0.0
    bad = []
    # Check of the reference data itself: the gradient of a weight matrix over a batch of B samples has
    # rank <= B. A larger rank means the saved copy was damaged (its memory was written by something else).
    max_rank = 0
    for r in ranks:
        for d in dumps[r]["local"]:
            for t in d.values():
                if t.dim() == 2:
                    sv = np.linalg.svd(t.double().numpy(), compute_uv=False)
                    max_rank = max(max_rank, int((sv > 1e-6 * sv[0]).sum()))
    for step in sorted(per_rank[ranks[0]]):
        reps = {r: per_rank[r][step] for r in ranks}
        local = {r: {n: t.reshape(-1).double().numpy() for n, t in dumps[r]["local"][step].items()} for r in ranks}
        n_red = len(reps[ranks[0]]["reductions"])
        assert all(len(reps[r]["reductions"]) == n_red for r in ranks)
        results = []
        for k in range(n_red):
            vals = [_values(reps[r]["reductions"][k]["contrib"], reps[r]["params"], local[r], results, world)
                    for r in ranks]
            assert len({len(v) for v in vals}) == 1
            results.append(sum(vals))
        states = {r: classify(reps[r]) for r in ranks}
        # ---- the "applied" classification against the real numbers
        slices = {r: {n: ((v[0], v[1].numel()) if isinstance(v, tuple) else (0, v.numel()))
                      for n, v in dumps[r]["averaged"][step].items()} for r in ranks}
        own_mem = set(reps[ranks[0]]["own_memory"])
        for name, o in applied(reps, slices).items():
            if name in own_mem:
                tot_all, tot = tot, split
            tot["applied_tensors"] += 1
            tot["applied_" + o["state"]] += 1
            differs_somewhere = False
            for r, first, ok, wrong in o["_masks"]:
                v = dumps[r]["averaged"][step][name]
                actual = (v[1] if isinstance(v, tuple) else v).reshape(-1).double().numpy()
                naive = (sum(local[q][name] for q in ranks) / world)[first:first + len(actual)]
                scale = max(float(np.abs(actual).max()), 1e-30)
                same = np.abs(naive - actual) / scale <= tol
                tot["applied_elements"] += len(actual)
                tot["applied_elements_called_correct"] += int(ok.sum())
                tot["applied_elements_called_correct_and_equal_to_true_average"] += int((ok & same).sum())
                tot["applied_elements_called_wrong"] += int(wrong.sum())
                tot["applied_elements_called_wrong_and_different_from_true_average"] += int((wrong & ~same).sum())
                differs_somewhere |= bool((~same).any())
            if o["state"] == "correct":
                tot["applied_correct_tensors_equal_to_true_average"] += not differs_somewhere
            if o["state"] == "wrong":
                tot["applied_wrong_tensors_different_from_true_average"] += differs_somewhere
            if name in own_mem:
                tot = tot_all
        for r in ranks:
            for name, actual in dumps[r]["averaged"][step].items():
                if name in own_mem:
                    tot_all, tot = tot, split
                # (start of the slice inside the parameter, values); older dumps hold whole parameters
                first, actual = actual if isinstance(actual, tuple) else (0, actual)
                actual = actual.reshape(-1).double().numpy()
                b, lo, hi = reps[r]["stored"][name]
                lo, hi = lo + first, lo + first + len(actual)
                lab = reps[r]["state"][b].cut(lo, hi)
                pred = _values(lab, reps[r]["params"], local[r], results, world)
                naive = (sum(local[q][name] for q in ranks) / world)[first:first + len(actual)]
                ok = ~np.isnan(pred)
                scale = max(float(np.abs(actual).max()), 1e-30)
                err = np.abs(pred[ok] - actual[ok]) / scale
                wrong = int((err > tol).sum())
                tot["elements"] += len(pred)
                tot["elements_predicted"] += int(ok.sum())
                tot["elements_predicted_and_matching"] += int(ok.sum()) - wrong
                # elements where a correct run would have given a different number
                # (only meaningful for the part of the tensor that belongs to this rank's partition;
                #  counted where the all_reduce result was stored)
                is_res = ok & (lab.kind == RESULT)
                differs = np.abs(naive - actual) / scale > tol
                tot["predicted_result_elements"] += int(is_res.sum())
                tot["of_those_different_from_a_correct_run"] += int((is_res & differs).sum())
                tot["of_those_different_and_matching"] += int((is_res & differs & (np.abs(pred - actual) / scale <= tol)).sum())
                tot["tensors"] += 1
                tot["tensors_fully_predicted"] += bool(ok.all())
                tot["tensors_fully_predicted_and_matching"] += bool(ok.all() and wrong == 0)
                if err.size:
                    worst = max(worst, float(err[err <= tol].max()) if (err <= tol).any() else 0.0)
                if name in own_mem:
                    tot = tot_all
                if wrong:
                    bad.append({"step": step, "rank": r, "tensor": name, "wrong_elements": wrong,
                                "reduced_in_own_memory": name in own_mem,
                                "max_rel_err": float(err.max()),
                                "handed_over_states": {q: states[q].get(name, {}).get("state") for q in ranks}})
    return {"tolerance_rel": tol, "largest_rank_of_a_saved_local_weight_gradient": max_rank,
            "buffered_parameters": {k: int(v) for k, v in tot.items()},
            "parameters_reduced_in_own_memory": {k: int(v) for k, v in split.items()},
            "largest_rel_err_among_matching": worst,
            "tensors_with_wrong_elements": len(bad),
            "of_those_reduced_in_own_memory": sum(b["reduced_in_own_memory"] for b in bad), "examples": bad[:10]}


# --------------------------------------------------------------------- cli
def table(per_rank):
    lines = ["per tensor, in the order of the gradient copies: '.' intact, 'X' corrupted, '?' unknown"]
    for rank, steps in sorted(per_rank.items()):
        lines.append(f"rank {rank}")
        for step, rep in sorted(steps.items()):
            st = classify(rep)
            lines.append(f"  step {step}: " + "".join({"intact": ".", "corrupted": "X", "unknown": "?"}[st[n]["state"]]
                                                        for n in rep["home"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--out")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--gap-us", type=float, default=DEFAULT_GAP_US)
    ap.add_argument("--validate")
    args = ap.parse_args()
    per_rank = load_dir(args.trace_dir, args.gap_us)
    if args.validate:
        print(json.dumps(validate(per_rank, args.validate), indent=1))
        return
    counts, foreign, sim = {}, collections.Counter(), 0
    for rank, steps in per_rank.items():
        c = counts.setdefault(rank, collections.Counter())
        for rep in steps.values():
            foreign.update(rep["foreign_writers"])
            sim += rep["simultaneous_pairs"]
            for x in classify(rep).values():
                c[x["state"]] += 1
    if not args.quiet:
        print(table(per_rank))
    print("totals per rank:", json.dumps({r: dict(c) for r, c in counts.items()}))
    print("pairs treated as simultaneous:", sim, "| foreign writers:", dict(foreign))
    if args.out:
        json.dump({str(r): {str(s): classify(rep) for s, rep in st.items()} for r, st in per_rank.items()},
                  open(args.out, "w"))


if __name__ == "__main__":
    main()
