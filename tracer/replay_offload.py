"""Task 3 (ZeRO-2, optimizer on the CPU, gradient accumulation), version 3: what each parameter's gradient sum
really was, from the staging memory.

usage: replay_offload.py TRACE_DIR [--out FILE] [--gap US]
       replay_offload.py TRACE_DIR --validate VALIDATE_DIR [--gap US]
       (TRACE_DIR holds rankN.trace.json from join.py; VALIDATE_DIR holds rankN.pt from
        repro/offload/train.py --validate)

In a micro-step with accumulation, for every parameter p of its partition a rank issues
    H2D(p)    host-side sum A(p) -> staging(p)                         (copy stream)
    ADD(p)    staging(p) += G(p)  (the averaged gradient of this micro-step)   (reduction stream)
    FINAL(p)  staging(p) -> host: the new sum (copy_gradients_to_cpu), or at the last micro-step of a step the
              rank's part -> the optimizer's fp32 gradient (async_inplace_copy_grad_to_fp32_buffer_from_gpu)
Staging buffers of different parameters can share memory (the pool hands freed memory out again). The program
goes through every operation that touches staging memory in the order the GPU ran them (start time; operations
of one stream keep their order) and keeps, for every 4-byte element, a symbolic content:
    (A(q) of micro-step m at element e, [G(p1) at element e1, G(p2) at e2, ...]).
Two operations that touch the same bytes, are not ordered by the program (streams, events, waits, host
synchronisation; tracer/check.py) and ran less than GAP microseconds apart make the elements they share UNKNOWN.
What FINAL(p) read is then compared with what it should have read (A(p) + G(p), element for element).
Only internal fields are used for the memory (regions and offsets the recorder assigned from real addresses).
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
    return trace["records"], trace["meta"]


def _overlap(x, y):
    return x[0] == y[0] and x[1] < y[1] + y[2] and y[1] < x[1] + x[2]


NEVER = "never-written"
# version 5: the host-to-device copy of a parameter's sum is issued in accumulate_gradients, or (prefetch) at the
# start of backward() for the parameters whose gradients come first
H2D_FNS = ("accumulate_gradients", "backward")


def _is_h2d(r):
    return r["name"] == "aten::copy_" and _fn(r) in H2D_FNS and bool(r.get("op_param"))
FINAL_FNS = ("copy_gradients_to_cpu", "async_inplace_copy_grad_to_fp32_buffer_from_gpu")
# version 4: the norm of the rank's part of p, used for gradient clipping, is read from the staging memory either
# at the last micro-step (set_norm_for_param_grad_in_gpu) or in step() from a kept view of it
NORM_FNS = ("set_norm_for_param_grad_in_gpu", "complete_grad_norm_calculation_for_cpu_offload")


def _runs_set(runs, a, b, f):
    """runs: sorted [[a, b, lab]] covering some range; replace [a, b) by f(old label) piecewise."""
    out = []
    for x0, x1, lab in runs:
        if x1 <= a or x0 >= b:
            out.append([x0, x1, lab])
            continue
        if x0 < a:
            out.append([x0, a, lab])
        out.append([max(x0, a), min(x1, b), f(lab)])
        if x1 > b:
            out.append([b, x1, lab])
    return out


def _runs_get(runs, a, b):
    return [[max(x0, a), min(x1, b), lab] for x0, x1, lab in runs if x0 < b and x1 > a]


def replay_rank(records, gap_us=DEFAULT_GAP_US):
    """-> ({micro: {param: entry}}, counters). entry: "lo"/"n" (element offset in its region and number of
    elements of staging(p)), "add_read" and "final_read": [[first, end, label], ...] in p's element numbers. A label
    is UNKNOWN, NEVER, or [q, micro of q's copy, shift, [[p', shift'], ...]]: element i held A(q)[i + shift] plus
    G(p')[i + shift'] for each p'."""
    pairs = find_pairs(records)
    ops = [r for r in records if r["type"] == "op"]
    h2d = [r for r in ops if _is_h2d(r)]
    regions = {w[0] for r in h2d for w in r["writes"]}
    by_seq = {r["seq"]: r for r in ops}
    touch = [r for r in ops if any(x[0] in regions for x in r["reads"] + r["writes"])]
    stats = collections.Counter()
    # races: conflicting, unordered, and closer than the gap
    race = collections.defaultdict(list)  # seq -> [(region, lo, hi) bytes]
    for x, y, f in pairs:
        if f["buf"] not in regions:
            continue
        if x["t_end_us"] + gap_us <= y["t_start_us"] or y["t_end_us"] + gap_us <= x["t_start_us"]:
            stats["unordered_but_apart"] += 1
            continue
        stats["race"] += 1
        race[x["seq"]].append((f["buf"], f["lo"], f["hi"]))
        race[y["seq"]].append((f["buf"], f["lo"], f["hi"]))
    content = {reg: [[0, 1 << 40, NEVER]] for reg in regions}  # element units
    own = {}  # (micro, p) -> (region, element lo, n)
    for r in h2d:
        (reg, lo, nb), = r["writes"]
        own[(r["micro"], r["op_param"])] = (reg, lo // 4, nb // 4)
    out = collections.defaultdict(dict)

    def owner(r, reg, lo):
        """(micro, param) whose staging buffer r touches: r's own tag, else the buffer of r's micro-step that
        holds element lo (a read in step() of a view kept since the last micro-step)."""
        if r.get("op_param"):
            return (r["micro"], r["op_param"])
        hit = [k for k, (rg, plo, n) in own.items() if k[0] == r["micro"] and rg == reg and plo <= lo < plo + n]
        assert len(hit) == 1, (r["seq"], hit)
        return hit[0]

    def read(r, reg, lo, hi, key=None):
        """content of [lo, hi) elements as seen by r, relative labels for r's parameter."""
        key = key or (r["micro"], r["op_param"])
        _, plo, _ = own[key]
        runs = []
        for x0, x1, lab in _runs_get(content[reg], lo, hi):
            if lab in (UNKNOWN, NEVER):
                rel = lab
            else:
                (q, mq, qlo), adds = lab
                rel = [q, mq, plo - qlo, sorted([pp, plo - pl] for pp, pl in adds)]
            runs.append([x0 - plo, x1 - plo, rel])
        for rg, b0, b1 in race.get(r["seq"], ()):
            if rg == reg:
                runs = _runs_set(runs, b0 // 4 - plo, b1 // 4 - plo, lambda _: UNKNOWN)
        return runs

    for r in sorted(touch, key=lambda r: (r["t_start_us"], r["seq"])):
        fn = _fn(r)
        if _is_h2d(r):
            (reg, lo, nb), = r["writes"]
            label = ((r["op_param"], r["micro"], lo // 4), ())
            content[reg] = _runs_set(content[reg], lo // 4, (lo + nb) // 4, lambda _: label)
            kind = "h2d"
        elif r["name"] == "aten::add_" and fn == "accumulate_gradients":
            (reg, lo, nb), = [w for w in r["writes"] if w[0] in regions]
            out[r["micro"]].setdefault(r["op_param"], {})["add_read"] = read(r, reg, lo // 4, (lo + nb) // 4)
            plo = lo // 4
            tag = (r["op_param"], plo)
            content[reg] = _runs_set(content[reg], lo // 4, (lo + nb) // 4,
                                     lambda lab: lab if lab in (UNKNOWN, NEVER) else (lab[0], lab[1] + (tag,)))
            kind = "add"
        elif r["name"] == "aten::copy_" and fn in FINAL_FNS:
            (reg, lo, nb), = [x for x in r["reads"] if x[0] in regions]
            e = out[r["micro"]].setdefault(r["op_param"], {})
            _, plo, _ = own[(r["micro"], r["op_param"])]
            e["final_read"] = read(r, reg, lo // 4, (lo + nb) // 4)
            e["final_fn"] = fn
            kind = "final"
        elif r["name"] == "aten::_to_copy" and fn in NORM_FNS and any(x[0] in regions for x in r["reads"]):
            (reg, lo, nb), = [x for x in r["reads"] if x[0] in regions]
            key = owner(r, reg, lo // 4)
            e = out[key[0]].setdefault(key[1], {})
            assert "norm_read" not in e, (r["seq"], key)
            e["norm_read"] = read(r, reg, lo // 4, (lo + nb) // 4, key)
            kind = "norm"
        else:
            assert not any(w[0] in regions for w in r["writes"]), r
            kind = "other_read"
        stats[kind] += 1
        for rg, b0, b1 in race.get(r["seq"], ()):
            if any(w[0] == rg for w in r["writes"]):
                content[rg] = _runs_set(content[rg], b0 // 4, b1 // 4, lambda _: UNKNOWN)
    for (m, p), (reg, lo, n) in own.items():
        e = out[m][p]
        e["lo"], e["n"], e["region"] = lo, n, reg
        assert "add_read" in e and "final_read" in e, (m, p, sorted(e))
    return dict(out), stats


def candidates(lab):
    return lab


ZERO, OK, BAD, UNK = 0, 1, 2, 3


def gold(rep, numel, owned, accum, n_micro, zeros_harmless=True, carry=True, owned_only=True, with_norms=False,
         norm_reads=True):
    """Correct/wrong labels for one rank, from the replay alone (no numbers).

    rep      replay_rank() output for the rank
    numel    param -> number of elements
    owned    param -> (start, end) of the part of the param this rank owns (params of the rank's partition only)
    State of every element of a param's host-side sum: ZERO (never written: zeros, which is also the right value
    before anything was accumulated), OK, BAD, UNK. What FINAL(p) read at element i is right when it is A(p)[i] +
    G(p)[i] with A(p) right, or A(q)[j] + G(p)[i] with both host sums still zeros (the first micro-step of the
    first step). Anything else (another parameter's gradient added, p's own gradient missing because a later copy
    overwrote the sum before it was read, another parameter's sum) is wrong.
    -> kept[(step, micro, p)] after non-last micro-steps, handed[(step, p)], each "correct"/"wrong"/"unknown",
       judged on the owned part only; with with_norms also norms[(step, p)]: what the norm of the owned part was
       computed from (version 4), judged the same way (norm_reads=False: taken to be what the copy read).
    The switches give what simpler (wrong) ideas of the fault would answer (taskgen/offload/build.py)."""
    state = {p: np.full(numel[p], ZERO, dtype=np.int8) for p in owned}
    kept, handed, norms = {}, {}, {}

    def label(arr):
        if (arr == BAD).any():
            return "wrong"
        if (arr == UNK).any():
            return "unknown"
        return "correct"

    def judge(p, m, reads):
        out = np.full(numel[p], UNK, dtype=np.int8)
        for i0, i1, lab in reads:
            if lab == UNKNOWN:
                continue
            if lab == NEVER:
                out[i0:i1] = BAD
                continue
            q, _, shift, adds = lab
            mine = state[p][i0:i1] if carry else np.where(state[p][i0:i1] == ZERO, ZERO, OK)
            if [list(x) for x in adds] != [[p, 0]]:
                out[i0:i1] = BAD
            elif q == p and shift == 0 and lab[1] == m:
                out[i0:i1] = np.where(mine == BAD, BAD, np.where(mine == UNK, UNK, OK))
            else:
                src = state[q][i0 + shift:i1 + shift] if q in state else np.full(i1 - i0, OK, dtype=np.int8)
                if not carry:
                    src = np.where(src == ZERO, ZERO, OK)
                out[i0:i1] = np.where((mine == ZERO) & (src == ZERO) & zeros_harmless, OK, BAD)
        return out

    for m in range(n_micro):
        step, micro = divmod(m, accum)
        new = {}
        for p in owned:
            e = rep.get(m, {}).get(p)
            if e is None:
                new[p] = np.full(numel[p], OK, dtype=np.int8)  # nothing added: the gradient of this micro-step only
                continue
            new[p] = judge(p, m, e["final_read"])
        if micro < accum - 1:
            for p, (a, b) in owned.items():
                state[p] = new[p]
                kept[(step, micro, p)] = label(new[p][a:b] if owned_only else new[p])
        else:
            for p, (a, b) in owned.items():
                handed[(step, p)] = label(new[p][a:b] if owned_only else new[p])
                e = rep.get(m, {}).get(p)
                if e is not None and "norm_read" in e:
                    norms[(step, p)] = label(judge(p, m, e["norm_read"])[a:b] if norm_reads else new[p][a:b])
    if with_norms:
        return kept, handed, norms
    return kept, handed


def applied_with_clipping(handed, norms, names, world, n_steps, logged_norm, clip):
    """applied[(step, p)] when the library clips the gradient by the global norm (clip > 0).

    handed[(rank, step, p)], norms[(rank, step, p)]: labels of the rank's part and of the norm the rank computed
    for it (gold(with_norms=True)). logged_norm[step]: the global norm the run computed (its log). The library
    divides every gradient by (norm + 1e-6) / clip when that is above 1. The factor is right when every norm read
    was right; a wrong norm gives a wrong factor when the run clipped (the right norm is either below the limit -
    no clipping was due - or a different number); when the run did not clip, whether clipping was due is not
    known from the recording."""
    out = {}
    for s in range(n_steps):
        nv = [v for (r, st, p), v in norms.items() if st == s]
        clipped = clip > 0 and (logged_norm[s] + 1e-6) / clip > 1
        if "wrong" in nv:
            factor = "wrong" if clipped else "unknown"
        elif "unknown" in nv:
            factor = "unknown"
        else:
            factor = "correct"
        for p in names:
            vs = [handed[(r, s, p)] for r in range(world) if (r, s, p) in handed] + [factor]
            out[(s, p)] = "wrong" if "wrong" in vs else "unknown" if "unknown" in vs else "correct"
    return out


def load_dir(trace_dir, gap_us=DEFAULT_GAP_US):
    per_rank = {}
    for path in sorted(glob.glob(os.path.join(trace_dir, "rank*.trace.json"))):
        rank = int(os.path.basename(path)[4:].split(".")[0])
        records, meta = load_rank(path)
        per_rank[rank] = replay_rank(records, gap_us)
    return per_rank


def validate(per_rank, vdir, accum, tol=1e-5):
    """Check the replay against the real numbers of a validation run.

    For every rank, step and parameter of the partition: the gradient the optimizer received (this rank's part)
    against the value the replay predicts (UNKNOWN elements are skipped), and against the correct value (sum over
    the step's micro-steps of the average over ranks).

    G(p) after the reduction: the average over the ranks on the part of p that the rank owns; elsewhere (a
    parameter that crosses into another rank's part) the rank's own gradient divided by the number of ranks
    (allreduce_and_copy_with_multiple_ranks copies the reduced values back only into the owner's part)."""
    data = {r: __import__("torch").load(os.path.join(vdir, f"rank{r}.pt")) for r in per_rank}
    world = len(data)
    names = list(data[0]["local"][0].keys())
    n_micro = len(data[0]["local"])
    avg = [{p: sum(data[r]["local"][m][p].double() for r in range(world)).numpy().reshape(-1) / world
            for p in names} for m in range(n_micro)]
    report = collections.Counter()
    details = []
    truth = {}
    n_steps = n_micro // accum
    sq = [[0.0] for _ in range(n_steps)]  # sum of squares of the correct gradient (all ranks' parts)
    handed_actual, correct_sum, norm_truth = {}, {}, {}
    for rank, (rep, stats) in per_rank.items():
        pos = data[rank]["position"]  # name -> [group, source_offset, dest_offset, num_elements]
        acc = {p: np.zeros(data[rank]["local"][0][p].numel()) for p in pos}  # host-side sums
        for m in range(n_micro):
            step, micro = divmod(m, accum)
            boundary = micro == accum - 1
            g = {}
            for p, (grp, src_off, dst_off, num) in pos.items():
                x = data[rank]["local"][m][p].double().numpy().reshape(-1) / world
                x[src_off:src_off + num] = avg[m][p][src_off:src_off + num]
                g[p] = x
            def predict(reads, shape):
                v = np.full(shape, np.nan)
                for i0, i1, lab in reads:
                    if lab in (UNKNOWN, NEVER):
                        continue
                    q, _, shift, adds = lab
                    x = acc[q][i0 + shift:i1 + shift].copy()
                    for pp, k in adds:
                        x += g[pp][i0 + k:i1 + k]
                    v[i0:i1] = x
                return v

            val = {}
            for p in pos:
                e = rep.get(m, {}).get(p)
                val[p] = g[p].copy() if e is None else predict(e["final_read"], g[p].shape)
            if not boundary:
                acc = val
                continue
            handed = data[rank]["handed"][step]
            flat = np.concatenate([t.double().numpy().reshape(-1) for t in handed])
            # version 4: the saved gradient was taken after the library's clipping; undo it
            gn, clip = data[rank].get("global_norm"), data[rank].get("clip", 0.0)
            if clip:
                factor = (gn[step] + 1e-6) / clip
                flat = flat * factor if factor > 1 else flat
            for p, (grp, src_off, dst_off, num) in pos.items():
                correct = sum(avg[step * accum + k][p] for k in range(accum))[src_off:src_off + num]
                sq[step][0] += float((correct ** 2).sum())
                handed_actual[(rank, step, p)] = flat[dst_off:dst_off + num]
                correct_sum[(rank, step, p)] = correct
                e = rep.get(m, {}).get(p)
                if clip and e is not None and "norm_read" in e:
                    actual_n = data[rank]["param_norm"][step][p]
                    pv = predict(e["norm_read"], g[p].shape)[src_off:src_off + num]
                    scale = max(np.linalg.norm(correct), 1e-12)
                    if np.isnan(pv).any():
                        report["norm_prediction_unknown"] += 1
                    else:
                        ok = abs(np.linalg.norm(pv) - actual_n) <= tol * scale
                        report["norm_prediction_matches" if ok else "norm_prediction_MISMATCH"] += 1
                    norm_truth[(rank, step, p)] = ("correct" if abs(np.linalg.norm(correct) - actual_n) <= tol * scale
                                                   else "wrong")
                actual = flat[dst_off:dst_off + num]
                pred = val[p][src_off:src_off + num]
                known = ~np.isnan(pred)
                correct = sum(avg[step * accum + k][p] for k in range(accum))[src_off:src_off + num]
                scale = max(np.abs(correct).max(), 1e-12)
                ok_pred = np.abs(actual - pred)[known].max(initial=0) <= tol * scale
                is_correct = np.abs(actual - correct).max() <= tol * scale
                report["prediction_matches" if ok_pred else "prediction_MISMATCH"] += 1
                report["elements_unknown"] += int((~known).sum())
                report["actually_correct" if is_correct else "actually_wrong"] += 1
                truth[(rank, step, p)] = "correct" if is_correct else "wrong"
                if not ok_pred:
                    details.append([rank, step, p, float(np.abs(actual - pred)[known].max() / scale)])
    handed_all, norms_all = {}, {}
    for rank, (rep, stats) in per_rank.items():
        pos = data[rank]["position"]
        numel = {p: data[rank]["local"][0][p].numel() for p in pos}
        owned = {p: (v[1], v[1] + v[3]) for p, v in pos.items()}
        _, handed, norms = gold(rep, numel, owned, accum, n_micro, with_norms=True)
        for (step, p), lab in handed.items():
            report["gold_" + lab + "_truth_" + truth[(rank, step, p)]] += 1
            handed_all[(rank, step, p)] = lab
        for (step, p), lab in norms.items():
            norms_all[(rank, step, p)] = lab
            if (rank, step, p) in norm_truth:
                report["norm_gold_" + lab + "_truth_" + norm_truth[(rank, step, p)]] += 1
    clip = data[0].get("clip", 0.0)
    if clip:
        # the whole gradient the optimizer used, after clipping, against the right one (right sum, factor from
        # the right global norm)
        gn = data[0]["global_norm"]
        names = sorted({p for (_, _, p) in handed_actual})
        gold_applied = applied_with_clipping(handed_all, norms_all, names, world, n_steps, gn, clip)
        for step in range(n_steps):
            f_act = max(1.0, (gn[step] + 1e-6) / clip)
            f_ok = max(1.0, (sq[step][0] ** 0.5 + 1e-6) / clip)
            report["steps_clipped_actual"] += f_act > 1
            report["steps_clipped_if_right"] += f_ok > 1
            for p in names:
                parts = [(handed_actual[k], correct_sum[k]) for k in handed_actual if k[1] == step and k[2] == p]
                a = np.concatenate([x for x, _ in parts]) / f_act
                c = np.concatenate([y for _, y in parts]) / f_ok
                scale = max(np.abs(c).max(), 1e-12)
                t = "correct" if np.abs(a - c).max() <= tol * scale else "wrong"
                report["applied_gold_" + gold_applied[(step, p)] + "_truth_" + t] += 1
    return dict(report), details[:40]


def summary(e, p):
    """How the final read of one entry went: own / other_added / own_missing / other_sum / unknown."""
    kinds = set()
    for i0, i1, lab in e["final_read"]:
        if lab in (UNKNOWN, NEVER):
            kinds.add("unknown" if lab == UNKNOWN else "never")
            continue
        q, _, shift, adds = lab
        if q != p or shift != 0:
            kinds.add("other_sum")
        if [p, 0] not in [list(x) for x in adds]:
            kinds.add("own_missing")
        if any(list(x) != [p, 0] for x in adds):
            kinds.add("other_added")
    return ",".join(sorted(kinds)) or "own"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--out")
    ap.add_argument("--gap", type=float, default=DEFAULT_GAP_US)
    ap.add_argument("--validate")
    ap.add_argument("--accum", type=int, default=3)
    args = ap.parse_args()
    per_rank = load_dir(args.trace_dir, args.gap)
    for rank, (rep, stats) in sorted(per_rank.items()):
        kinds = collections.Counter(summary(e, p) for m, ps in rep.items() for p, e in ps.items())
        print(f"rank {rank}: ops {dict(stats)}  final reads: {dict(kinds)}  micro-steps {sorted(rep)}")
    if args.out:
        json.dump({str(r): {str(m): v for m, v in rep.items()} for r, (rep, _) in per_rank.items()},
                  open(args.out, "w"))
    if args.validate:
        report, details = validate(per_rank, args.validate, args.accum)
        print("validation:", report)
        for d in details:
            print("  mismatch", d)


if __name__ == "__main__":
    main()
