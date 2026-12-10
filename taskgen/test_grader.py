"""Test the grader with answers that must be accepted and answers that must be rejected.

usage: test_grader.py [--task tasks/deepspeed-silent-divergence] [--run runs/v3]

The answers are built from the gold file, from the internal trace of the real
run and from the reference solution run with deliberately wrong assumptions (so
that each one is wrong, or right, for a known reason) and then graded by running
tests/grade.py exactly as the verifier does.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True  # do not leave __pycache__ inside the task directory
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tracer"))
from replay import classify as classify_replay, replay_rank  # noqa: E402

GOOD_SRC = {"source_file": "deepspeed/runtime/zero/stage_1_and_2.py", "function": "average_tensor", "buffer": "ipg_buffer"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=os.path.join(ROOT, "tasks", "deepspeed-silent-divergence"))
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "v3"))
    args = ap.parse_args()
    gold = json.load(open(os.path.join(args.task, "tests", "gold.json")))
    grade_py = os.path.join(args.task, "tests", "grade.py")
    acc = gold["accepted"]
    names = list(acc)
    q_rank, q_step = gold["rank"], gold["step"]
    strict = [n for n in names if len(acc[n]) == 1]  # exactly one accepted answer
    oversized = [n for n in names if len(acc[n]) == 2]  # "intact" or "unknown"
    ungraded = [n for n in names if len(acc[n]) == 3]
    assert strict and oversized
    other = {"intact": "corrupted", "corrupted": "intact"}

    right = {n: acc[n][0] if len(acc[n]) < 3 else "unknown" for n in names}

    def ans(tab, **over):
        a = dict(GOOD_SRC)
        a["handed_over"] = tab
        a["explanation"] = "test"
        a.update(over)
        return a

    def changed(n, v):
        t = dict(right)
        t[n] = v
        return t

    def rejected_for_a_reason(tab):
        """the table really differs from gold on a graded tensor (otherwise it would be a right answer)"""
        return any(tab[n] not in acc[n] for n in names)

    # ---- wrong but plausible tables
    # (1) the reference solution with wrong assumptions, on the files the agent gets
    spec = importlib.util.spec_from_file_location("solve", os.path.join(args.task, "solution", "solve.py"))
    solve = importlib.util.module_from_spec(spec)
    os.environ["APP_DIR"] = os.path.join(args.task, "environment", "data")
    spec.loader.exec_module(solve)
    order = [n for n, _ in solve.model_parameters()]
    assert order == names
    wrong_no_switch = solve.classify(q_rank, buffer_rule="only_buffered")[q_step]
    wrong_no_switch = {n: wrong_no_switch[n] for n in names}
    # (2) from the internal trace: only "another parameter's gradient was copied over it" counts as corruption;
    #     divisions and results written back by late reductions are ignored
    t = json.load(open(os.path.join(args.run, "buggy_traced", "trace", f"rank{q_rank}.trace.json")))
    detail = classify_replay(replay_rank(t)[q_step])
    wrong_copies_only = {n: ("corrupted" if detail[n]["other_gradient"] else
                             "unknown" if detail[n]["unknown"] else "intact") for n in names}
    # (3) the correct tables of other ranks / other steps
    others = {}
    for r in range(4):
        tr = t if r == q_rank else json.load(
            open(os.path.join(args.run, "buggy_traced", "trace", f"rank{r}.trace.json")))
        for step, rep in replay_rank(tr).items():
            if step >= 1 and (r, step) != (q_rank, q_step) and (r == q_rank or step == q_step):
                others[(r, step)] = {n: x["state"] for n, x in classify_replay(rep).items()}

    a_int = next(n for n in strict if acc[n] == ["intact"])
    a_cor = next(n for n in strict if acc[n] == ["corrupted"])
    cases = [
        # ---------------- must be accepted
        ("accept", "gold table", ans(right)),
        ("accept", "oversized parameters answered 'unknown' instead of 'intact'",
         ans({n: ("unknown" if n in oversized else v) for n, v in right.items()})),
        ("accept", "fault located at the buffer switch",
         ans(right, function="reduce_independent_p_g_buckets_and_remove_grads")),
        ("accept", "fault located in reduce_ipg_grads", ans(right, function="reduce_ipg_grads")),
        ("accept", "decorated spellings: absolute path, Class.method(), self.attr[index], capitals", {
            "source_file": "/app/src/deepspeed/runtime/zero/stage_1_and_2.py",
            "function": "DeepSpeedZeroOptimizer.average_tensor()",
            "buffer": "self.ipg_buffer[self.ipg_index]",
            "handed_over": {n: v.upper() for n, v in right.items()},
        }),
        ("accept", "extra keys in the table are ignored", ans({**right, "blocks.99.weight": "intact"})),
        # ---------------- must be rejected: wrong table
        ("reject", "every tensor 'intact' (nothing went wrong)", ans({n: "intact" for n in names})),
        ("reject", "every tensor 'corrupted'", ans({n: "corrupted" for n in names})),
        ("reject", "every tensor 'unknown'", ans({n: "unknown" for n in names})),
        ("reject", "wrong model: an oversized parameter does not switch the buffer", ans(wrong_no_switch)),
        ("reject", "wrong model: only gradients copied over each other count, late divisions/results ignored",
         ans(wrong_copies_only)),
        ("reject", "gold table with one oversized parameter answered 'corrupted'",
         ans(changed(oversized[0], "corrupted"))),
        ("reject", "one tensor that must be 'intact' answered 'unknown'", ans(changed(a_int, "unknown"))),
        ("reject", "one tensor that must be 'corrupted' answered 'unknown'", ans(changed(a_cor, "unknown"))),
        ("reject", "gold table inverted (intact <-> corrupted)",
         ans({n: other.get(v, v) for n, v in right.items()})),
        # ---------------- must be rejected: malformed table
        ("reject", "one tensor missing", ans({n: v for n, v in right.items() if n != names[0]})),
        ("reject", "a value that is not one of the three words", ans(changed(names[0], "fine"))),
        ("reject", "a number as value", ans(changed(names[0], 0))),
        ("reject", "a boolean as value", ans(changed(names[0], True))),
        ("reject", "table given as a list", ans([right[n] for n in names])),
        ("reject", "table under the old key name", {**GOOD_SRC, "contributed": right}),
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
    if ungraded:
        cases += [
            ("accept", "tensors the recording does not decide answered 'intact'",
             ans({n: ("intact" if n in ungraded else v) for n, v in right.items()})),
            ("accept", "tensors the recording does not decide answered 'corrupted'",
             ans({n: ("corrupted" if n in ungraded else v) for n, v in right.items()})),
        ]
    assert rejected_for_a_reason(wrong_no_switch) and rejected_for_a_reason(wrong_copies_only)
    n_other_same = 0
    for (r, step), tab in sorted(others.items()):
        if rejected_for_a_reason(tab):
            cases.append(("reject", f"the correct table of rank {r}, step {step}", ans(tab)))
        else:
            n_other_same += 1  # that rank/step happens to have a table that is also right here
    # every graded tensor changed on its own, one at a time, must be rejected
    for n in strict:
        cases.append(("reject", None, ans(changed(n, other[acc[n][0]]))))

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
    print(f"(plus {n_single} answers with exactly one graded tensor flipped, each expected to be rejected)")
    print(f"(tables of other ranks/steps that are also right for this question, not used: {n_other_same})")
    print(f"{n_acc} answers that must be accepted, {n_rej} that must be rejected: "
          f"{'ALL JUDGED CORRECTLY' if not bad else str(bad) + ' MISJUDGED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
