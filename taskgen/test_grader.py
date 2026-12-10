"""Test the grader with answers that must be accepted and answers that must be rejected.

usage: test_grader.py [--task tasks/deepspeed-silent-divergence] [--run runs/final]

The answers are built from the internal trace of the real run (so that each one
is wrong, or right, for a known reason) and then graded by running
tests/grade.py exactly as the verifier does.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GOOD_SRC = {"source_file": "deepspeed/runtime/zero/stage_1_and_2.py", "function": "average_tensor", "buffer": "ipg_buffer"}


def load_internal(run, rank):
    t = json.load(open(os.path.join(run, "buggy_traced", "trace", f"rank{rank}.trace.json")))
    return t["records"], {int(k): v for k, v in t["buf_names"].items()}


def ipg_of(r, names):
    """Which ipg buffers (serial numbers) an op touches."""
    return {b for b, _, _ in r["reads"] + r["writes"] if names.get(b, "").startswith("ipg_buffer")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=os.path.join(ROOT, "tasks", "deepspeed-silent-divergence"))
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "final"))
    args = ap.parse_args()
    gold = json.load(open(os.path.join(args.task, "tests", "gold.json")))
    grade_py = os.path.join(args.task, "tests", "grade.py")

    # choose the rank with most manifested pairs to draw examples from
    rank = max(gold["ranks"], key=lambda k: len(gold["ranks"][k]["manifested"]))
    R, names = load_internal(args.run, int(rank))
    man = [tuple(p) for p in gold["ranks"][rank]["manifested"]]
    rest = [tuple(p) for p in gold["ranks"][rank]["unordered_not_manifested"]]
    allpairs = set(man) | set(rest)

    def first_with(name, stream):
        return next(p for p in man if R[p[0]]["name"] == name and R[p[0]]["stream"] == stream)

    p_allreduce = first_with("nccl::all_reduce", 16)
    p_div = first_with("aten::div_", 20)
    p_copy = first_with("aten::copy_", 20)
    other_rank = next(k for k in gold["ranks"] if k != rank and gold["ranks"][k]["manifested"])
    p_other = tuple(gold["ranks"][other_rank]["manifested"][-1])

    # --- building blocks for wrong answers
    ops = [r for r in R if r["type"] == "op"]
    fills = [r for r in ops if r["stream"] == 7 and r["name"] == "aten::copy_" and ipg_of(r, names)]
    reduces = [r for r in ops if r["stream"] in (16, 20) and ipg_of(r, names)]
    # W: a fill and the reduction of the SAME bucket (properly ordered by the library)
    ordered = next((f["seq"], x["seq"]) for f in fills for x in reduces
                   if x["seq"] > f["seq"] and ipg_of(f, names) == ipg_of(x, names) and
                   (f["seq"], x["seq"]) not in allpairs and x["seq"] - f["seq"] < 40)
    # W: reduction on one buffer and a later fill of the OTHER buffer, overlapping in time
    other_buf = next((x["seq"], f["seq"]) for x in reduces for f in fills
                     if f["seq"] > x["seq"] and f["step"] == x["step"] and not (ipg_of(f, names) & ipg_of(x, names))
                     and f["t_start_us"] < x["t_end_us"])
    # W: two fills of the same buffer from different buckets (same stream)
    same_stream = next((a["seq"], b["seq"]) for a in fills for b in fills
                       if b["seq"] > a["seq"] + 10 and ipg_of(a, names) == ipg_of(b, names) and a["step"] == b["step"])
    # W: two all_reduce calls
    ar = [r["seq"] for r in ops if r["name"] == "nccl::all_reduce"]
    non_op = next(r["seq"] for r in R if r["type"] == "event_wait" and r["seq"] > p_allreduce[0])
    wrong_rank = next(k for k in gold["ranks"]
                      if k != rank and list(p_allreduce) not in gold["ranks"][k]["manifested"])

    def ans(pair, rank_=rank, **over):
        a = dict(GOOD_SRC)
        a["trace_pair"] = {"rank": int(rank_), "first_seq": pair[0], "second_seq": pair[1]}
        a["explanation"] = "test"
        a.update(over)
        return a

    cases = [
        # ---------------- must be accepted
        ("accept", "all_reduce vs the copy that overwrites its buffer", ans(p_allreduce)),
        ("accept", "div_ on the reduction stream vs the overwriting copy; fault located at the buffer switch",
         ans(p_div, function="reduce_independent_p_g_buckets_and_remove_grads")),
        ("accept", "partition copy on the reduction stream vs the overwriting copy; fault located in reduce_ipg_grads",
         ans(p_copy, function="reduce_ipg_grads")),
        ("accept", "pair given in the opposite order", ans((p_allreduce[1], p_allreduce[0]))),
        ("accept", "a pair from a different rank", ans(p_other, rank_=other_rank)),
        ("accept", "decorated spellings: absolute path, Class.method(), self.attr[index], numbers as strings", {
            "source_file": "/app/src/deepspeed/runtime/zero/stage_1_and_2.py",
            "function": "DeepSpeedZeroOptimizer.average_tensor()",
            "buffer": "self.ipg_buffer[self.ipg_index]",
            "trace_pair": {"rank": str(rank), "first_seq": str(p_div[0]), "second_seq": str(p_div[1])},
        }),
        # ---------------- must be rejected
        ("reject", "not ordered, but in this run the later op started after the earlier finished", ans(rest[0])),
        ("reject", "a copy and the reduction of the same bucket (ordered by the library)", ans(ordered)),
        ("reject", "reduction of one buffer and a concurrent copy into the OTHER buffer", ans(other_buf)),
        ("reject", "two copies into the same buffer on the same stream", ans(same_stream)),
        ("reject", "two all_reduce calls", ans((ar[3], ar[5]))),
        ("reject", "right pair numbers but for the wrong rank", ans(p_allreduce, rank_=wrong_rank)),
        ("reject", "one of the two records is not an op", ans((p_allreduce[0], non_op))),
        ("reject", "the same op twice", ans((p_allreduce[0], p_allreduce[0]))),
        ("reject", "right pair, wrong function (allreduce_bucket)", ans(p_allreduce, function="allreduce_bucket")),
        ("reject", "right pair, wrong function (backward)", ans(p_allreduce, function="backward")),
        ("reject", "right pair, wrong buffer (grads_in_partition)", ans(p_allreduce, buffer="grads_in_partition")),
        ("reject", "right pair, wrong file (engine.py)", ans(p_allreduce,
                                                           source_file="deepspeed/runtime/engine.py")),
        ("reject", "right pair, wrong file (stage3.py)", ans(p_allreduce,
                                                            source_file="deepspeed/runtime/zero/stage3.py")),
        ("reject", "right source, no trace_pair", dict(GOOD_SRC)),
        ("reject", "rank that does not exist", ans(p_allreduce, rank_=9)),
        ("reject", "seq out of range", ans((10**7, 10**7 + 1))),
        ("reject", "trace_pair fields are not numbers", {**GOOD_SRC, "trace_pair": {"rank": "zero", "first_seq": None, "second_seq": []}}),
        ("reject", "answer is a JSON list", [1, 2, 3]),
        ("reject", "answer file is not JSON", "the bug is in average_tensor"),
        ("reject", "answer file is empty", ""),
        ("reject", "answer file is missing", None),
    ]

    bad = 0
    n_acc = n_rej = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (want, desc, answer) in enumerate(cases):
            path = os.path.join(tmp, f"answer_{i}.json")
            if answer is not None:
                with open(path, "w") as f:
                    f.write(answer if isinstance(answer, str) else json.dumps(answer))
            env = dict(os.environ, ANSWER_PATH=path)
            proc = subprocess.run([sys.executable, grade_py], env=env, capture_output=True, text=True)
            got = "accept" if proc.returncode == 0 else "reject"
            ok = got == want
            bad += not ok
            n_acc += want == "accept"
            n_rej += want == "reject"
            print(f"{'ok  ' if ok else 'FAIL'} expected {want:6s} got {got:6s} | {desc}")
            if not ok:
                print(proc.stdout, proc.stderr)
    print(f"{n_acc} answers that must be accepted, {n_rej} that must be rejected: "
          f"{'ALL JUDGED CORRECTLY' if not bad else str(bad) + ' MISJUDGED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
