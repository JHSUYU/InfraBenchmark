"""What did each rank actually feed into the gradient average?

usage: contrib.py TRACE_DIR [--out FILE] [--quiet]
       (TRACE_DIR holds rankN.trace.json, the internal traces from join.py)

Background. In every training step each rank copies the gradient of every model
parameter into a bucket buffer ("fill", on the compute stream). When the bucket
is full its whole buffer is averaged over the ranks IN PLACE ("reduction":
aten::div_ on the reduction stream, then nccl::all_reduce on the communication
stream; both overwrite the buffer with their result).

For every (rank, step, parameter tensor T) this program decides what the buffer
bytes of T held when the reduction of T's bucket ran on the GPU. It looks at
every GPU operation that wrote those bytes ("writers": fills, the div_/all_reduce
of other reductions, anything else), with the times at which the GPU really
executed them:

    own            the last writer before T's reduction was T's own fill
    replaced       the last writer was the fill of another parameter P
                   ("source"): the rank contributed its gradient of P
    stale          the last writer was another reduction: the bytes held the
                   already averaged result of an earlier bucket ("source" names
                   the tensor of that earlier bucket), not a gradient of this rank
    indeterminate  the recorded times do not decide it: some writer overlapped
                   in time with the window [div_ start, all_reduce end] of T's
                   reduction, or the last writer overlapped in time with another
                   writer, or it covered only part of T's bytes

Everything is taken from the recording, nothing is assumed:
    which bytes               reads/writes: [buffer serial, byte offset, length]
    which parameter a fill is for        "fill_param" (noted by the recorder
                                         from DeepSpeed's own local variable)
    which parameters a reduction is for  "bucket_params" (DeepSpeed's own list)
    when                      GPU start/end times from the profiler

"margin_us" says how far (in microseconds) the nearest writer is from changing
the classification. It is used to pick questions that do not depend on timer
precision.

tracer/validate_contrib.py checks these classifications against real gradient
values from a separate run.
"""
import argparse
import glob
import json
import os
import re

FILL_FN = "reduce_independent_p_g_buckets_and_remove_grads"
INF = float("inf")


def _fn(frame):
    return frame.rsplit(":", 1)[-1]


def _overlap(a, b):
    return a[0] == b[0] and a[1] < b[1] + b[2] and b[1] < a[1] + a[2]


def analyse(records, buf_names):
    """-> {step: {tensor: info}} for one rank."""
    ipg = {int(k) for k, v in buf_names.items() if v.startswith("ipg_buffer")}
    steps = {}
    for r in records:
        if r["type"] == "op":
            steps.setdefault(r["step"], []).append(r)
    result = {}
    for step, ops in sorted(steps.items()):
        fills = [r for r in ops if r.get("fill_param") and r["name"] == "aten::copy_" and r["where"]
                 and _fn(r["where"][0]) == FILL_FN]
        divs = [r for r in ops if r["name"] == "aten::div_" and r["where"] and _fn(r["where"][0]) == "average_tensor"]
        ars = [r for r in ops if r["name"] == "nccl::all_reduce" and r.get("bucket_params")]
        if not fills and not divs:
            continue
        assert len(divs) == len(ars), (step, len(divs), len(ars))
        by_param = {}
        for f in fills:
            assert len(f["writes"]) == 1 and f["writes"][0][0] in ipg, f
            assert f["fill_param"] not in by_param, ("parameter filled twice in a step", step, f["fill_param"])
            by_param[f["fill_param"]] = f

        # ---- every GPU operation of this step that writes bucket-buffer bytes
        writers = []
        for f in fills:
            writers.append({"kind": "fill", "s": f["t_start_us"], "e": f["t_end_us"], "range": f["writes"][0],
                            "param": f["fill_param"], "seq": f["seq"]})
        reductions = []
        for div, ar in zip(divs, ars):
            assert div["bucket_params"] == ar["bucket_params"], (div, ar)
            assert div["seq"] < ar["seq"] and div["t_end_us"] <= ar["t_start_us"]
            assert len(div["writes"]) == 1 and div["writes"][0] in [list(w) for w in ar["writes"]], (div, ar)
            red = {"kind": "reduction", "s": div["t_start_us"], "e": ar["t_end_us"], "range": div["writes"][0],
                   "params": div["bucket_params"], "seq": div["seq"], "div": div, "ar": ar}
            reductions.append(red)
            writers.append(red)
        known = {f["seq"] for f in fills} | {d["seq"] for d in divs} | {a["seq"] for a in ars}
        for r in ops:
            if r["seq"] in known:
                continue
            for w in r["writes"]:
                if w[0] in ipg:
                    writers.append({"kind": "other", "s": r["t_start_us"], "e": r["t_end_us"], "range": w,
                                    "seq": r["seq"], "name": r["name"]})

        info = {}
        for red in reductions:
            for name in red["params"]:
                own = by_param[name]
                rng = own["writes"][0]
                assert _overlap(rng, red["range"]), (name, rng, red["range"])
                assert own["t_end_us"] <= red["s"], "own fill must be ordered before its reduction"
                ws = [w for w in writers if w is not red and _overlap(w["range"], rng)]
                started = [w for w in ws if w["s"] < red["e"]]
                later = [w for w in ws if w["s"] >= red["e"]]
                state, source, margin, last = "indeterminate", None, None, None
                if not any(w["e"] > red["s"] for w in started):
                    last = max(started, key=lambda w: w["e"])
                    rest = [w for w in started if w is not last]
                    if not any(w["e"] > last["s"] for w in rest):
                        margin = min([red["s"] - last["e"]] + [w["s"] - red["e"] for w in later] +
                                     [last["s"] - w["e"] for w in rest])
                        if last["kind"] == "fill" and last["range"] == rng:
                            state, source = ("own" if last["param"] == name else "replaced"), last["param"]
                        elif last["kind"] == "reduction":
                            state = "stale"
                            same = [p for p in last["params"] if by_param[p]["writes"][0] == rng]
                            source = same[0] if len(same) == 1 else None
                        else:
                            margin = None
                info[name] = {
                    "state": state,
                    "source": source,
                    "margin_us": None if margin is None else round(margin, 1),
                    "last_writer_seq": None if last is None else last["seq"],
                    "range": rng,
                    "fill_seq": own["seq"],
                    "div_seq": red["div"]["seq"],
                    "allreduce_seq": red["ar"]["seq"],
                    "allreduce_end_us": red["ar"]["t_end_us"],
                    "fill_seqs_on_these_bytes": [w["seq"] for w in ws if w["kind"] == "fill"],
                    "other_writers": sorted({w["name"] for w in ws if w["kind"] == "other"}),
                }
        result[step] = info
    return result


def block_of(name):
    m = re.fullmatch(r"blocks\.(\d+)\.(weight|bias)", name)
    return int(m.group(1)), m.group(2)


def load_dir(trace_dir):
    out = {}
    for path in sorted(glob.glob(os.path.join(trace_dir, "rank*.trace.json"))):
        rank = int(re.search(r"rank(\d+)\.trace\.json$", path).group(1))
        t = json.load(open(path))
        out[rank] = analyse(t["records"], t["buf_names"])
    return out


def table(per_rank):
    lines = ["per tensor, in the order the reductions ran: '.' own, number = the rank contributed its gradient of the "
             "block that many blocks earlier in the model, 's' stale (result of an earlier reduction), "
             "'?' indeterminate"]
    for rank, steps in sorted(per_rank.items()):
        lines.append(f"rank {rank}")
        for step, info in sorted(steps.items()):
            cells = []
            for name, x in sorted(info.items(), key=lambda kv: kv[1]["fill_seq"]):
                if x["state"] == "own":
                    cells.append(".")
                elif x["state"] == "replaced":
                    cells.append(str(block_of(name)[0] - block_of(x["source"])[0]))
                elif x["state"] == "stale":
                    cells.append("s")
                else:
                    cells.append("?")
            lines.append(f"  step {step}: " + " ".join(f"{c:>2}" for c in cells))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--out")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    per_rank = load_dir(args.trace_dir)
    counts = {}
    others = set()
    for rank, steps in per_rank.items():
        c = counts.setdefault(rank, {"own": 0, "replaced": 0, "stale": 0, "indeterminate": 0})
        for info in steps.values():
            for x in info.values():
                c[x["state"]] += 1
                others.update(x["other_writers"])
    if not args.quiet:
        print(table(per_rank))
    print("totals per rank:", json.dumps(counts))
    print("other operations that wrote bucket-buffer bytes:", sorted(others))
    if args.out:
        json.dump({str(r): {str(s): i for s, i in st.items()} for r, st in per_rank.items()}, open(args.out, "w"))


if __name__ == "__main__":
    main()
