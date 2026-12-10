"""Test the grader with answers that must be accepted and answers that must be rejected.

usage: test_grader.py [--task tasks/deepspeed-silent-divergence] [--run runs/v2]

The answers are built from the gold file and from the internal trace of the
real run (so that each one is wrong, or right, for a known reason) and then
graded by running tests/grade.py exactly as the verifier does.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tracer"))
from contrib import analyse, block_of  # noqa: E402

GOOD_SRC = {"source_file": "deepspeed/runtime/zero/stage_1_and_2.py", "function": "average_tensor", "buffer": "ipg_buffer"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=os.path.join(ROOT, "tasks", "deepspeed-silent-divergence"))
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "v2"))
    args = ap.parse_args()
    gold = json.load(open(os.path.join(args.task, "tests", "gold.json")))
    grade_py = os.path.join(args.task, "tests", "grade.py")
    exp = gold["expected"]
    names = list(exp)
    own = {n: block_of(n)[0] for n in names}
    graded = [n for n in names if exp[n] is not None]
    ungraded = [n for n in names if exp[n] is None]
    assert graded and ungraded

    def table(fill_ungraded):
        return {n: (exp[n] if exp[n] is not None else fill_ungraded(n)) for n in names}

    right = table(lambda n: "unknown")

    def ans(tab, **over):
        a = dict(GOOD_SRC)
        a["contributed"] = tab
        a["explanation"] = "test"
        a.update(over)
        return a

    def changed(n, v):
        t = dict(right)
        t[n] = v
        return t

    # plausible wrong models, computed from the internal trace of the same rank and step
    t = json.load(open(os.path.join(args.run, "buggy_traced", "trace", f"rank{gold['rank']}.trace.json")))
    info = analyse(t["records"], t["buf_names"])[gold["step"]]
    by_seq = {r["seq"]: r for r in t["records"]}

    def fills_only(n):
        """Wrong model: only later gradient copies count; results written back by other reductions are ignored."""
        x = info[n]
        div_start = by_seq[x["div_seq"]]["t_start_us"]
        fills = [by_seq[q] for q in x["fill_seqs_on_these_bytes"]]
        if any(f["t_end_us"] > div_start and f["t_start_us"] < x["allreduce_end_us"] for f in fills):
            return "unknown"
        before = [f for f in fills if f["t_end_us"] <= div_start]
        return block_of(max(before, key=lambda f: f["t_end_us"])["fill_param"])[0]

    wrong_fills_only = {n: fills_only(n) for n in names}
    # the gold table of a different rank for the same step
    other_rank = next(r for r in range(8) if r != gold["rank"])
    t2 = json.load(open(os.path.join(args.run, "buggy_traced", "trace", f"rank{other_rank}.trace.json")))
    info2 = analyse(t2["records"], t2["buf_names"])[gold["step"]]
    other_table = {
        n: (block_of(x["source"])[0] if x["state"] in ("own", "replaced") else "other" if x["state"] == "stale" else
            "unknown") for n, x in info2.items()
    }
    a_block, a_other = next(n for n in graded if exp[n] != "other"), next(n for n in graded if exp[n] == "other")

    cases = [
        # ---------------- must be accepted
        ("accept", "gold table, 'unknown' for the tensors the recording does not decide", ans(right)),
        ("accept", "same, but the undecided tensors answered with their own block", ans(table(lambda n: own[n]))),
        ("accept", "same, but the undecided tensors answered with 'other'", ans(table(lambda n: "other"))),
        ("accept", "fault located at the buffer switch",
         ans(right, function="reduce_independent_p_g_buckets_and_remove_grads")),
        ("accept", "fault located in reduce_ipg_grads", ans(right, function="reduce_ipg_grads")),
        ("accept", "decorated spellings: absolute path, Class.method(), self.attr[index], numbers as strings, capitals", {
            "source_file": "/app/src/deepspeed/runtime/zero/stage_1_and_2.py",
            "function": "DeepSpeedZeroOptimizer.average_tensor()",
            "buffer": "self.ipg_buffer[self.ipg_index]",
            "contributed": {n: (str(v) if isinstance(v, int) else v.upper()) for n, v in right.items()},
        }),
        ("accept", "extra keys in the table are ignored", ans({**right, "blocks.99.weight": 3})),
        # ---------------- must be rejected: wrong table
        ("reject", "every tensor answered with its own block (nothing went wrong)", ans(dict(own))),
        ("reject", "wrong model: only later gradient copies considered, written-back results ignored",
         ans(wrong_fills_only)),
        ("reject", "gold table with the 'other' tensors answered as their own block",
         ans({n: (own[n] if exp[n] == "other" else v) for n, v in right.items()})),
        ("reject", "gold table with the replaced tensors answered as their own block",
         ans({n: (own[n] if isinstance(exp[n], int) else v) for n, v in right.items()})),
        ("reject", "every tensor 'unknown'", ans({n: "unknown" for n in names})),
        ("reject", "every tensor 'other'", ans({n: "other" for n in names})),
        ("reject", f"the correct table of a different rank (rank {other_rank}) for the same step", ans(other_table)),
        ("reject", "one graded tensor answered 'unknown'", ans(changed(a_block, "unknown"))),
        ("reject", "one tensor that must be a block index answered 'other'", ans(changed(a_block, "other"))),
        ("reject", "one tensor that must be 'other' answered with a block index", ans(changed(a_other, own[a_other]))),
        ("reject", "one block index off by two", ans(changed(a_block, (exp[a_block] + 2) % gold["n_blocks"]))),
        # ---------------- must be rejected: malformed table
        ("reject", "one tensor missing", ans({n: v for n, v in right.items() if n != ungraded[0]})),
        ("reject", "block index out of range on an ungraded tensor", ans(changed(ungraded[0], 99))),
        ("reject", "negative block index on an ungraded tensor", ans(changed(ungraded[0], -1))),
        ("reject", "a value that is not an integer, 'other' or 'unknown'", ans(changed(ungraded[0], 3.5))),
        ("reject", "a boolean as value", ans(changed(ungraded[0], True))),
        ("reject", "table given as a list", ans([right[n] for n in names])),
        ("reject", "right source, no table", dict(GOOD_SRC)),
        # ---------------- must be rejected: wrong source location with the right table
        ("reject", "right table, wrong function (allreduce_bucket)", ans(right, function="allreduce_bucket")),
        ("reject", "right table, wrong function (backward)", ans(right, function="backward")),
        ("reject", "right table, wrong buffer (grads_in_partition)", ans(right, buffer="grads_in_partition")),
        ("reject", "right table, wrong file (engine.py)", ans(right, source_file="deepspeed/runtime/engine.py")),
        ("reject", "right table, wrong file (stage3.py)", ans(right, source_file="deepspeed/runtime/zero/stage3.py")),
        # ---------------- must be rejected: unreadable
        ("reject", "answer is a JSON list", [1, 2, 3]),
        ("reject", "answer file is not JSON", "the bug is in average_tensor"),
        ("reject", "answer file is empty", ""),
        ("reject", "answer file is missing", None),
    ]
    # every graded tensor changed on its own, one at a time, must be rejected
    for n in graded:
        wrong = own[n] if exp[n] == "other" else "other"
        cases.append(("reject", None, ans(changed(n, wrong))))
    # sanity: the wrong models really differ from gold on a graded tensor (otherwise they would be right answers)
    assert any(wrong_fills_only[n] != exp[n] for n in graded)
    assert any(other_table[n] != exp[n] for n in graded)

    bad = n_acc = n_rej = n_single = 0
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
            if desc is None:
                n_single += 1
                if ok:
                    continue
                desc = "a single graded tensor changed"
            print(f"{'ok  ' if ok else 'FAIL'} expected {want:6s} got {got:6s} | {desc}")
            if not ok:
                print(proc.stdout, proc.stderr)
    print(f"(plus {n_single} answers with exactly one graded tensor changed, each expected to be rejected)")
    print(f"{n_acc} answers that must be accepted, {n_rej} that must be rejected: "
          f"{'ALL JUDGED CORRECTLY' if not bad else str(bad) + ' MISJUDGED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
