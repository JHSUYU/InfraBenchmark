"""Task 3 (ZeRO-2, optimizer on the CPU, gradient accumulation): what was added from the shared scratch buffer.

usage: replay_offload.py TRACE_DIR [--out FILE] [--gap US]
       replay_offload.py TRACE_DIR --validate VALIDATE_DIR [--gap US]
       (TRACE_DIR holds rankN.trace.json from join.py; VALIDATE_DIR holds rankN.pt from
        repro/offload/train.py --validate)

In a micro-step with accumulation, for every parameter p of its partition a rank issues
    H2D(p)   host-side accumulator of p  -> scratch[0:numel(p)]      (copy stream)
    ADD(p)   grad(p) += scratch[0:numel(p)]                           (reduction stream)
    D2H(p)   grad(p) -> host-side accumulator of p   (not at the last micro-step of a step)
The scratch buffer is the same memory for every parameter. For each ADD the program finds, element by element,
which H2D wrote what the ADD read:
  * H2D and ADD whose order the program guarantees (streams, events, waits, host synchronisation; found by
    tracer/check.py) are taken in that order;
  * for an H2D whose order with the ADD is not guaranteed, the measured GPU times decide when the two lie at
    least GAP microseconds apart; otherwise the elements that H2D wrote are UNKNOWN for that ADD.
The H2D copies all run on one stream, so they are in a definite order among themselves.

Values: the program then follows the values. grad(p, m) is the averaged gradient of micro-step m (the reduction
is correct in this library copy), acc(p) is what the last D2H(p) wrote (zeros before the first one). The value an
ADD adds at element i is acc(q)[i] of the parameter q whose H2D wrote element i last. What the optimizer receives
for p at the end of a step is grad(p, last) + added.

Output per rank and micro-step and parameter: the source of element 0 of what was added (all H2D writes start at
element 0, so any other parameter's H2D that wrote before the ADD read shows there), and per step and parameter
whether the gradient handed to the optimizer is correct.
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check import find_pairs  # noqa: E402

DEFAULT_GAP_US = 50.0
UNKNOWN = "?"


def _fn(r):
    for x in r.get("where", ()):
        if "/deepspeed/" in x:
            return x.rsplit(":", 1)[-1]
    return None


def load_rank(path):
    trace = json.load(open(path))
    records = trace["records"]
    scratch = [(rid, off) for rid, off, name in trace["named_ranges"] if name == "offload_scratch"]
    assert len(scratch) == 1, scratch
    return records, scratch[0][0], trace["meta"]


def replay_rank(records, scratch_region, gap_us=DEFAULT_GAP_US):
    """-> {micro: {param: {"source": [(lo, hi, src_param, src_micro_of_h2d) or UNKNOWN label], ...}}} and the
    list of micro-steps with an accumulation, plus the order of D2H copies."""
    pairs = find_pairs(records)
    unordered = collections.defaultdict(set)
    for a, b, f in pairs:
        unordered[a["seq"]].add(b["seq"])
        unordered[b["seq"]].add(a["seq"])
    by_seq = {r["seq"]: r for r in records}
    h2d, adds, d2h = [], [], []
    for r in records:
        if r["type"] != "op" or "op_param" not in r:
            continue
        fn = _fn(r)
        if r["name"] == "aten::copy_" and fn == "accumulate_gradients" and any(
                w[0] == scratch_region for w in r["writes"]):
            h2d.append(r)
        elif r["name"] == "aten::add_" and fn == "accumulate_gradients":
            adds.append(r)
        elif r["name"] == "aten::copy_" and fn == "copy_gradients_to_cpu":
            d2h.append(r)
    h2d.sort(key=lambda r: r["seq"])
    out = collections.defaultdict(dict)
    stats = collections.Counter()
    for a in adds:
        rd = [x for x in a["reads"] if x[0] == scratch_region]
        assert len(rd) == 1, a
        lo, n = rd[0][1], rd[0][2]
        # segments over [lo, lo+n): list of [start, end, label]
        segs = [[lo, lo + n, None]]

        def put(s, e, label):
            nonlocal segs
            new = []
            for x0, x1, lab in segs:
                if x1 <= s or x0 >= e:
                    new.append([x0, x1, lab])
                    continue
                if x0 < s:
                    new.append([x0, s, lab])
                new.append([max(x0, s), min(x1, e), label])
                if x1 > e:
                    new.append([e, x1, lab])
            segs = new

        for w in h2d:
            ws = [x for x in w["writes"] if x[0] == scratch_region]
            w0, w1 = ws[0][1], ws[0][1] + ws[0][2]
            if w1 <= lo or w0 >= lo + n:
                continue
            if w["seq"] in unordered[a["seq"]]:
                if w["t_end_us"] + gap_us <= a["t_start_us"]:
                    kind = "before"
                elif w["t_start_us"] >= a["t_end_us"] + gap_us:
                    kind = "after"
                else:
                    kind = "race"
            else:
                kind = "before" if w["seq"] < a["seq"] else "after"
            stats[kind] += 1
            if kind == "before":
                put(w0, w1, (w["op_param"], w.get("micro")))
            elif kind == "race":
                # either this copy landed before the add read the memory, or not: keep both possibilities
                new = []
                for x0, x1, lab in segs:
                    if x1 <= w0 or x0 >= w1:
                        new.append([x0, x1, lab])
                        continue
                    if x0 < w0:
                        new.append([x0, w0, lab])
                    old = lab[1:] if isinstance(lab, list) and lab and lab[0] == UNKNOWN else [lab]
                    new.append([max(x0, w0), min(x1, w1), [UNKNOWN] + old + [(w["op_param"], w.get("micro"))]])
                    if x1 > w1:
                        new.append([w1, x1, lab])
                segs = new
        out[a.get("micro")][a["op_param"]] = {
            "seq": a["seq"],
            "bytes": [lo, lo + n],
            "segments": [[x0 - lo, x1 - lo, lab] for x0, x1, lab in segs],
        }
    return dict(out), stats, [(r.get("micro"), r["op_param"], r["seq"]) for r in d2h]


def candidates(lab):
    """The possible (param, micro) sources of a segment."""
    if isinstance(lab, list) and lab and lab[0] == UNKNOWN:
        return [tuple(x) for x in lab[1:]]
    return [tuple(lab)]


def source_of_first(entry):
    lab = entry["segments"][0][2]
    if lab is None:
        return "none?"
    c = {x[0] for x in candidates(lab)}
    return c.pop() if len(c) == 1 else "unknown"


ZERO, OK, BAD, UNK = 0, 1, 2, 3


def gold(rep, numel, owned, accum, n_micro, zeros_harmless=True, carry=True, owned_only=True):
    """Correct/wrong labels for one rank, from the replay alone (no numbers).

    rep      replay_rank() output for the rank
    numel    param -> number of elements
    owned    param -> (start, end) of the part of the param this rank owns (params of the rank's partition only)
    State of every element of a param's host-side accumulator: ZERO (never written: zeros, which is also the right
    value before anything was accumulated), OK, BAD, UNK. An add for p reading, at element i, what the copy of q
    put there gives the right value if q is p (and p's accumulator was right), or if both accumulators were still
    zeros (the first micro-step of the first step). A segment whose source is undecided gets every possibility.
    -> kept[(step, micro, p)] after non-last micro-steps, handed[(step, p)], each "correct"/"wrong"/"unknown",
       judged on the owned part only.
    The switches give what simpler (wrong) ideas of the fault would answer (taskgen/offload/build.py): adding
    another parameter's zeros counts as harm; a wrong sum is not carried into the later micro-steps; the whole
    tensor is judged instead of the rank's part."""
    state = {p: np.full(numel[p], ZERO, dtype=np.int8) for p in owned}
    kept, handed = {}, {}

    def label(arr):
        if (arr == BAD).any():
            return "wrong"
        if (arr == UNK).any():
            return "unknown"
        return "correct"

    for m in range(n_micro):
        step, micro = divmod(m, accum)
        new = {}
        for p in owned:
            e = rep.get(m, {}).get(p)
            if e is None:
                new[p] = np.full(numel[p], OK, dtype=np.int8)  # nothing added: the gradient of this micro-step only
                continue
            out = np.empty(numel[p], dtype=np.int8)
            for b0, b1, lab in e["segments"]:
                i0, i1 = b0 // 4, b1 // 4
                mine = state[p][i0:i1] if carry else np.where(state[p][i0:i1] == ZERO, ZERO, OK)
                outs = []
                for q, _ in candidates(lab):
                    if q == p:
                        o = np.where(mine == BAD, BAD, np.where(mine == UNK, UNK, OK))
                    else:
                        src = state[q][i0:i1] if q in state else np.full(i1 - i0, ZERO + 9, dtype=np.int8)
                        o = np.where((mine == ZERO) & (src == ZERO) & zeros_harmless, OK, BAD)
                    outs.append(o.astype(np.int8))
                o = outs[0]
                for x in outs[1:]:
                    o = np.where(o == x, o, UNK).astype(np.int8)
                out[i0:i1] = o
            new[p] = out
        if micro < accum - 1:
            for p, (a, b) in owned.items():
                state[p] = new[p]
                kept[(step, micro, p)] = label(new[p][a:b] if owned_only else new[p])
        else:
            for p, (a, b) in owned.items():
                handed[(step, p)] = label(new[p][a:b] if owned_only else new[p])
    return kept, handed


def load_dir(trace_dir, gap_us=DEFAULT_GAP_US):
    per_rank = {}
    for path in sorted(glob.glob(os.path.join(trace_dir, "rank*.trace.json"))):
        rank = int(os.path.basename(path)[4:].split(".")[0])
        records, region, meta = load_rank(path)
        per_rank[rank] = replay_rank(records, region, gap_us)
    return per_rank


def validate(per_rank, vdir, accum, tol=1e-5):
    """Check the replay against the real numbers of a validation run.

    For every rank, step and parameter of the partition: the gradient the optimizer received (this rank's slice)
    against the value the replay predicts (elements with an UNKNOWN source are skipped), and against the correct
    value (sum over the step's micro-steps of the average over ranks).

    After the reduction a rank's gradient of p is the average over the ranks on the part of p that the rank owns;
    elsewhere (a parameter that crosses into another rank's part) it is the rank's own gradient divided by the
    number of ranks (allreduce_and_copy_with_multiple_ranks copies the reduced values back only into the part of
    the rank that owns them)."""
    data = {r: __import__("torch").load(os.path.join(vdir, f"rank{r}.pt")) for r in per_rank}
    world = len(data)
    names = list(data[0]["local"][0].keys())
    n_micro = len(data[0]["local"])
    avg = [{p: sum(data[r]["local"][m][p].double() for r in range(world)).numpy().reshape(-1) / world
            for p in names} for m in range(n_micro)]
    report = collections.Counter()
    details = []
    truth = {}
    for rank, (rep, stats, _) in per_rank.items():
        pos = data[rank]["position"]  # name -> [group, source_offset, dest_offset, num_elements]
        acc = {}  # param -> host accumulator values (full numel)
        for m in range(n_micro):
            step, micro = divmod(m, accum)
            boundary = micro == accum - 1
            grad = {}
            for p, (grp, src_off, dst_off, num) in pos.items():
                # After the reduction a rank's gradient of p is the average over the ranks on the part of p that
                # the rank owns; elsewhere (a parameter that crosses into another rank's part) it is the rank's own
                # gradient divided by the number of ranks.
                g = data[rank]["local"][m][p].double().numpy().reshape(-1) / world
                g[src_off:src_off + num] = avg[m][p][src_off:src_off + num]
                e = rep.get(m, {}).get(p)
                if e is not None:
                    added = np.zeros_like(g)
                    unknown = np.zeros(g.shape, dtype=bool)
                    for b0, b1, lab in e["segments"]:
                        i0, i1 = b0 // 4, b1 // 4
                        if lab is None or (isinstance(lab, list) and lab and lab[0] == UNKNOWN):
                            unknown[i0:i1] = True  # never written (not expected), or undecided
                        else:
                            src = acc.get(lab[0])
                            added[i0:i1] = src[i0:i1] if src is not None else 0.0
                    g = g + added
                    grad[p] = (g, unknown)
                else:
                    grad[p] = (g, np.zeros(g.shape, dtype=bool))
            if not boundary:
                for p in pos:
                    acc[p] = grad[p][0]
            else:
                handed = data[rank]["handed"][step]
                flat = np.concatenate([t.double().numpy().reshape(-1) for t in handed])
                for p, (grp, src_off, dst_off, num) in pos.items():
                    actual = flat[dst_off:dst_off + num]
                    pred, unk = grad[p][0][src_off:src_off + num], grad[p][1][src_off:src_off + num]
                    correct = sum(avg[step * accum + k][p] for k in range(accum))[src_off:src_off + num]
                    scale = max(np.abs(correct).max(), 1e-12)
                    ok_pred = np.abs(actual - pred)[~unk].max(initial=0) <= tol * scale
                    is_correct = np.abs(actual - correct).max() <= tol * scale
                    report[("prediction_matches" if ok_pred else "prediction_MISMATCH")] += 1
                    report[("actually_correct" if is_correct else "actually_wrong")] += 1
                    truth[(rank, step, p)] = "correct" if is_correct else "wrong"
                    if not ok_pred:
                        details.append([rank, step, p, float(np.abs(actual - pred)[~unk].max() / scale)])
    # the labels from the replay alone, against the truth
    for rank, (rep, stats, _) in per_rank.items():
        pos = data[rank]["position"]
        numel = {p: data[rank]["local"][0][p].numel() for p in pos}
        owned = {p: (v[1], v[1] + v[3]) for p, v in pos.items()}
        _, handed = gold(rep, numel, owned, accum, n_micro)
        for (step, p), lab in handed.items():
            t = truth[(rank, step, p)]
            report["gold_" + lab + "_truth_" + t] += 1
    return dict(report), details[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--out")
    ap.add_argument("--gap", type=float, default=DEFAULT_GAP_US)
    ap.add_argument("--validate")
    ap.add_argument("--accum", type=int, default=3)
    args = ap.parse_args()
    per_rank = load_dir(args.trace_dir, args.gap)
    for rank, (rep, stats, d2h) in sorted(per_rank.items()):
        src = collections.Counter()
        for m, ps in rep.items():
            for p, e in ps.items():
                s = source_of_first(e)
                src["own" if s == p else ("unknown" if s == "unknown" else "other")] += 1
        print(f"rank {rank}: H2D/ADD pairs {dict(stats)}  sources of element 0: {dict(src)}  micro-steps {sorted(rep)}")
    if args.out:
        json.dump({str(r): {str(m): v for m, v in rep.items()} for r, (rep, _, _) in per_rank.items()},
                  open(args.out, "w"))
    if args.validate:
        report, details = validate(per_rank, args.validate, args.accum)
        print("validation:", report)
        for d in details:
            print("  mismatch", d)


if __name__ == "__main__":
    main()
