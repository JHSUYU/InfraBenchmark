"""Reference solution of task 2 that uses only the agent's files (APP_DIR, default /app) and the standard library.

Written by a pilot agent (Claude Opus 5.5, pilot 35b, 2026-12-12) during a trial run; one change by us: the first
bucket buffer of a backward pass is held by backward()'s local `buf_0` until the pass returns (events.py,
HOLD_BUF0). It replays PyTorch's caching allocator for the compute stream's large blocks from the trace (host
times of ops and event records, GPU times of the reduce stream for delayed frees), with the starting layout read
from the optimizer's constructor (robust_presets: other layouts), and calls a copied gradient "wrong" if an op that
writes its block after it was freed ends before the bucket copy starts.

usage: solve.py [--preset NAME] [--all OUT.json]
    default: write APP_DIR/answer.json
    --all:   write the verdict of every fc entry ("rank|step|tensor" -> correct / wrong / ambiguous) to OUT.json
"""
import argparse
import collections
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim2 import verdicts, amb_pairs, RP  # noqa: E402
from parse import load, pushes  # noqa: E402

APP = os.environ.get("APP_DIR", "/app")


def all_entries(preset):
    P = {r: pushes(load(r)) for r in range(4)}
    out = {}
    for r in range(4):
        amb = amb_pairs(r)
        c = collections.defaultdict(collections.Counter)
        for bits in itertools.product([True, False], repeat=len(amb)):
            for key, (v, d) in verdicts(r, preset, dict(zip(amb, bits)), P[r]).items():
                c[key][v] += 1
        for (st, n), cnt in c.items():
            out[f"{r}|{st}|{n}"] = next(iter(cnt)) if len(cnt) == 1 else "ambiguous"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="base")
    ap.add_argument("--all")
    args = ap.parse_args()
    presets = dict(RP.presets)
    ent = all_entries(presets[args.preset])
    if args.all:
        json.dump(ent, open(args.all, "w"))
        return
    q = json.load(open(os.path.join(APP, "questions.json")))

    def local(r, s, p):
        v = ent.get(f"{r}|{s}|{p}", "correct")  # not packed into the bucket: reduced in place, record_stream'd
        return "unknown" if v == "ambiguous" else v

    def applied(s, p):
        vs = [local(r, s, p) for r in range(4)]
        return "wrong" if "wrong" in vs else "unknown" if "unknown" in vs else "correct"

    ans = {"source_file": "fleetrain/runtime/shard/ondemand_optimizer.py", "function": "__push_to_grad_queue",
           "local_gradient": [dict(e, value=local(e["rank"], e["step"], e["tensor"])) for e in q["local_gradient"]],
           "applied": [dict(e, value=applied(e["step"], e["tensor"])) for e in q["applied"]],
           "explanation": "record_stream() is called with the gradient's own allocation stream (a no-op), so the "
                          "gradient memory goes back to the compute stream's pool while the reduce-stream copy has "
                          "not read it; values from a replay of the caching allocator over the trace."}
    json.dump(ans, open(os.path.join(APP, "answer.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
