"""Check tracer/contrib.py against real numbers.

usage: validate_contrib.py RUN_DIR
       RUN_DIR is a run made with  train.py --trace --validate :
           RUN_DIR/trace/rankN.trace.json   internal trace (after join.py)
           RUN_DIR/validate/rankN.pt        per step: the gradients this rank
                                            computed itself ("local") and the
                                            averaged gradients it ended up with
                                            for the parameters it owns ("averaged")

contrib.py claims, from GPU timing and buffer identity alone, what each rank's
bucket buffer held for every parameter tensor T when T's bucket was averaged:
its own gradient ("own"), its gradient of another parameter ("replaced"), or
the result of an earlier reduction ("stale"). If that is right, the result of
the reduction of T is

    result[T]  ==  sum over ranks r of  content_r[T] / world_size
    content_r[T] = local_r[source]      for own / replaced
                 = result[source]       for stale

and the rank that owns T ends up with result[T]. This script computes that from
the saved gradients, bucket by bucket, and compares it with what the GPUs
actually produced. It only predicts where the trace is conclusive:

    * no rank is "indeterminate" for T, and every "stale" source is itself a
      result that could be predicted, and
    * on the owning rank no later fill touched T's bytes between the end of the
      all_reduce and the end of the copy that stores the result. If such a fill
      finished before that copy started, the prediction is instead that the
      owner stored its own raw gradient of that fill's parameter.

"naive" is the prediction a correct run would give (every rank contributes its
own gradient of T).
"""
import collections
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contrib import _fn, analyse  # noqa: E402

TOL = 1e-5


def rel_err(pred, actual):
    return float((pred - actual).abs().max() / actual.abs().max().clamp_min(1e-30))


def main():
    run = sys.argv[1]
    ranks = sorted(
        int(f[4:-len(".trace.json")]) for f in os.listdir(os.path.join(run, "trace")) if f.endswith(".trace.json"))
    world = len(ranks)
    traces = {r: json.load(open(os.path.join(run, "trace", f"rank{r}.trace.json"))) for r in ranks}
    records = {r: traces[r]["records"] for r in ranks}
    info = {r: analyse(records[r], traces[r]["buf_names"]) for r in ranks}
    by_seq = {r: {x["seq"]: x for x in records[r]} for r in ranks}
    dumps = {r: torch.load(os.path.join(run, "validate", f"rank{r}.pt")) for r in ranks}
    n_steps = len(dumps[ranks[0]]["local"])

    count = collections.Counter()
    by_states = collections.defaultdict(lambda: [0, 0, 0])  # combination of states -> [predicted, matches, naive matches]
    worst = 0.0
    mismatches = []

    for step in range(n_steps):
        local = {r: dumps[r]["local"][step] for r in ranks}
        owner = {name: o for o in ranks for name in dumps[o]["averaged"][step]}
        result = {}  # tensor -> predicted result of its reduction (only where conclusive)
        order = sorted(info[ranks[0]][step], key=lambda n: info[ranks[0]][step][n]["div_seq"])
        for name in order:
            count["tensors_total"] += 1
            xs = {r: info[r][step][name] for r in ranks}
            contents = []
            for r in ranks:
                st, src = xs[r]["state"], xs[r]["source"]
                if st in ("own", "replaced"):
                    contents.append(local[r][src].reshape(-1))
                elif st == "stale" and src in result:
                    contents.append(result[src])
                else:
                    contents = None
                    break
            if contents is None:
                count["not_predicted_trace_inconclusive"] += 1
                continue
            result[name] = sum(c / world for c in contents)
            o = owner[name]
            actual = dumps[o]["averaged"][step][name].reshape(-1).float()
            naive = sum(local[r][name].reshape(-1) / world for r in ranks)
            # the owner's copy of the reduced result out of the bucket buffer
            x = xs[o]
            copies = [
                r for r in records[o]
                if r["type"] == "op" and r["step"] == step and r["name"] == "aten::copy_" and r["where"]
                and _fn(r["where"][0]) == "copy_grads_in_partition" and [list(a) for a in r["reads"]] == [x["range"]]
                and r["seq"] > x["allreduce_seq"]
            ]
            # the same bytes are reused by later buckets: the first such copy after the all_reduce is T's
            cp = min(copies, key=lambda r: r["seq"])
            assert name in cp["bucket_params"], (step, o, name, cp["bucket_params"])
            post = [f for f in (by_seq[o][q] for q in x["fill_seqs_on_these_bytes"])
                    if x["allreduce_end_us"] <= f["t_start_us"] < cp["t_end_us"]]
            if any(f["t_end_us"] > cp["t_start_us"] or f["writes"][0] != x["range"] for f in post):
                count["not_predicted_owner_copy_overlapped"] += 1
                continue
            if post:
                pred = local[o][max(post, key=lambda f: f["t_end_us"])["fill_param"]].reshape(-1)
                key = "owner stored a raw gradient written after the reduction"
            else:
                pred = result[name]
                key = "+".join(f"{n}x{k}" for k, n in sorted(collections.Counter(xs[r]["state"] for r in ranks).items()))
            err = rel_err(pred, actual)
            ok = err < TOL
            count["predicted"] += 1
            count["predicted_and_matches"] += ok
            b = by_states[key]
            b[0] += 1
            b[1] += ok
            b[2] += rel_err(naive, actual) < TOL
            if ok:
                worst = max(worst, err)
            else:
                mismatches.append({"step": step, "owner": o, "tensor": name, "rel_err": err, "case": key,
                                   "states": {r: (xs[r]["state"], xs[r]["source"]) for r in ranks}})

    print(json.dumps({"steps": n_steps, "ranks": world, "tolerance_rel": TOL, **{k: int(v) for k, v in count.items()},
                      "largest_rel_err_among_matches": worst,
                      "by_combination_of_states [predicted, matches, naive prediction matches]": dict(by_states),
                      "n_mismatches": len(mismatches), "mismatches": mismatches[:20]}, indent=1))


if __name__ == "__main__":
    main()
