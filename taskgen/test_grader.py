"""Test the grader with answers that must be accepted and answers that must be rejected.

usage: test_grader.py [--task tasks/silent-divergence] [--run runs/v4]

The answers are built from the gold file, from the internal trace of the real run and from the reference
solution run with deliberately wrong assumptions (so that each one is wrong, or right, for a known
reason). The named cases are graded by running tests/grade.py exactly as the verifier does; the many
"one graded entry flipped" cases are graded by calling the same grade() function in this process.
"""
import argparse
import copy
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


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=os.path.join(ROOT, "tasks", "silent-divergence"))
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "v4"))
    args = ap.parse_args()
    gold = json.load(open(os.path.join(args.task, "tests", "gold.json")))
    grade_py = os.path.join(args.task, "tests", "grade.py")
    grader = load(grade_py, "grade")
    os.environ["APP_DIR"] = os.path.join(args.task, "environment", "data")
    solve = load(os.path.join(args.task, "solution", "solve.py"), "solve")
    src = gold["source"]
    good_src = {"source_file": src["source_file_suffix"], "function": src["functions"][0], "buffer": src["buffer"]}
    steps, ranks = [str(s) for s in gold["steps"]], sorted(gold["handed_over"])
    names = list(gold["applied"][steps[0]])
    flip = {"intact": "corrupted", "corrupted": "intact", "correct": "wrong", "wrong": "correct"}

    def pick(accepted, fallback):
        return accepted[0] if len(accepted) == 1 else fallback

    right_h = {r: {s: {n: pick(a, "unknown") for n, a in gold["handed_over"][r][s].items()} for s in steps}
               for r in ranks}
    right_a = {s: {n: pick(a, "unknown") for n, a in gold["applied"][s].items()} for s in steps}

    def ans(h=right_h, a=right_a, **over):
        out = dict(good_src)
        out.update({"handed_over": h, "applied": a, "explanation": "test"})
        out.update(over)
        return out

    def wrong_somewhere(h, a):
        """the tables really differ from gold on a graded entry (otherwise they would be a right answer)"""
        return (any(h[r][s][n] not in gold["handed_over"][r][s][n] for r in ranks for s in steps for n in names) or
                any(a[s][n] not in gold["applied"][s][n] for s in steps for n in names))

    def strkeys(h, a):
        return {str(r): {str(s): t for s, t in v.items()} for r, v in h.items()}, {str(s): t for s, t in a.items()}

    # ---- wrong but plausible tables
    # (1) the reference solution with a wrong assumption: one gradient buffer instead of two alternating ones
    one_buffer = strkeys(*solve.solve(same_buffer=True))
    # (2) from the internal trace: only "another parameter's gradient was copied over it" counts as
    #     corruption; divisions and results written back by late reductions are ignored
    copies_only = {}
    for r in ranks:
        t = json.load(open(os.path.join(args.run, "buggy_traced", "trace", f"rank{r}.trace.json")))
        reps = replay_rank(t)
        copies_only[r] = {}
        for s in steps:
            d = classify_replay(reps[int(s)])
            copies_only[r][s] = {n: ("corrupted" if d[n]["other_gradient"] else "unknown" if d[n]["unknown"] else
                                     "intact") for n in names}
    # (3) "applied" derived naively from handed_over: wrong iff some rank handed over something corrupted
    #     (misses results that were overwritten before the owning rank copied them out)
    naive_a = {s: {n: ("wrong" if any(right_h[r][s][n] == "corrupted" for r in ranks) else
                       "unknown" if any(right_h[r][s][n] == "unknown" for r in ranks) else "correct")
                   for n in names} for s in steps}
    # (4) the steps counted from the wrong end / shifted by one
    shift_h = {r: {str(int(s) - 1): right_h[r][s] for s in steps} for r in ranks}
    shift_a = {str(int(s) - 1): right_a[s] for s in steps}
    cyc = dict(zip(steps, steps[1:] + steps[:1]))
    cyc_h = {r: {cyc[s]: right_h[r][s] for s in steps} for r in ranks}
    cyc_a = {cyc[s]: right_a[s] for s in steps}
    # (5) ranks mixed up
    rot = dict(zip(ranks, ranks[1:] + ranks[:1]))
    rot_h = {rot[r]: right_h[r] for r in ranks}

    def fill_ungraded(h_value, a_value):
        h = {r: {s: {n: pick(a, h_value) for n, a in gold["handed_over"][r][s].items()} for s in steps} for r in ranks}
        a = {s: {n: pick(acc, a_value) for n, acc in gold["applied"][s].items()} for s in steps}
        return h, a

    def without(d, *path):
        d = copy.deepcopy(d)
        x = d
        for k in path[:-1]:
            x = x[k]
        del x[path[-1]]
        return d

    def with_value(d, value, *path):
        d = copy.deepcopy(d)
        x = d
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = value
        return d

    h_i, a_i = fill_ungraded("intact", "correct")
    h_c, a_c = fill_ungraded("corrupted", "wrong")
    r0, s0, n0 = ranks[0], steps[0], names[0]
    cases = [
        # ---------------- must be accepted
        ("accept", "gold tables, 'unknown' where the recording does not decide", ans()),
        ("accept", "undecided entries answered 'intact' / 'correct'", ans(h_i, a_i)),
        ("accept", "undecided entries answered 'corrupted' / 'wrong'", ans(h_c, a_c)),
        ("accept", "fault located in the second accepted function", ans(function=src["functions"][1])),
        ("accept", "fault located in the third accepted function", ans(function=src["functions"][2])),
        ("accept", "decorated spellings: absolute path, Class.method(), self.attr[index], capitals, integer keys",
         {"source_file": "/app/src/" + src["source_file_suffix"], "function": "SomeClass." + src["functions"][0] + "()",
          "buffer": "self." + src["buffer"] + "[self.index]",
          "handed_over": {r: {s: {n: v.upper() for n, v in t.items()} for s, t in x.items()}
                          for r, x in right_h.items()}, "applied": right_a}),
        ("accept", "an extra step (the one that is only partly in the trace) and extra tensors are ignored",
         ans({r: {**x, str(int(steps[0]) - 1): right_h[r][steps[0]]} for r, x in right_h.items()},
             {**right_a, str(int(steps[0]) - 1): {**right_a[steps[0]], "blocks.9.x": "wrong"}})),
        # ---------------- must be rejected: wrong tables
        ("reject", "everything 'intact' / 'correct' (nothing went wrong)",
         ans({r: {s: {n: "intact" for n in names} for s in steps} for r in ranks},
             {s: {n: "correct" for n in names} for s in steps})),
        ("reject", "everything 'corrupted' / 'wrong'",
         ans({r: {s: {n: "corrupted" for n in names} for s in steps} for r in ranks},
             {s: {n: "wrong" for n in names} for s in steps})),
        ("reject", "everything 'unknown'",
         ans({r: {s: {n: "unknown" for n in names} for s in steps} for r in ranks},
             {s: {n: "unknown" for n in names} for s in steps})),
        ("reject", "right handed_over, everything in applied 'wrong'",
         ans(a={s: {n: "wrong" for n in names} for s in steps})),
        ("reject", "right applied, everything in handed_over 'corrupted'",
         ans(h={r: {s: {n: "corrupted" for n in names} for s in steps} for r in ranks})),
        ("reject", "wrong model: one gradient buffer instead of two alternating ones", ans(*one_buffer)),
        ("reject", "wrong model: only gradients copied over each other count (handed_over)", ans(h=copies_only)),
        ("reject", "steps shifted by one (first complete step missing)", ans(shift_h, shift_a)),
        ("reject", "right tables assigned to the wrong steps (rotated)", ans(cyc_h, cyc_a)),
        ("reject", "right tables assigned to the wrong ranks (rotated)", ans(h=rot_h)),
        ("reject", "gold tables inverted", ans({r: {s: {n: flip.get(v, v) for n, v in t.items()} for s, t in x.items()}
                                                 for r, x in right_h.items()},
                                                {s: {n: flip.get(v, v) for n, v in t.items()} for s, t in right_a.items()})),
        # ---------------- must be rejected: malformed
        ("reject", "one rank missing in handed_over", ans(h=without(right_h, r0))),
        ("reject", "one step missing in handed_over", ans(h=without(right_h, r0, s0))),
        ("reject", "one step missing in applied", ans(a=without(right_a, s0))),
        ("reject", "one tensor missing in handed_over", ans(h=without(right_h, r0, s0, n0))),
        ("reject", "one tensor missing in applied", ans(a=without(right_a, s0, n0))),
        ("reject", "a handed_over value from the other table's vocabulary", ans(h=with_value(right_h, "wrong", r0, s0, n0))),
        ("reject", "an applied value from the other table's vocabulary", ans(a=with_value(right_a, "intact", s0, n0))),
        ("reject", "a number as value", ans(a=with_value(right_a, 1, s0, n0))),
        ("reject", "applied missing", {**good_src, "handed_over": right_h}),
        ("reject", "handed_over missing", {**good_src, "applied": right_a}),
        ("reject", "tables given as lists", ans([1, 2], [3])),
        # ---------------- must be rejected: wrong source location with the right tables
        ("reject", "right tables, wrong function (backward)", ans(function="backward")),
        ("reject", "right tables, wrong function (the library's real, undisguised name)", ans(function="average_tensor")
         if "average_tensor" not in src["functions"] else ans(function="allreduce_bucket")),
        ("reject", "right tables, wrong buffer", ans(buffer="grads")),
        ("reject", "right tables, wrong file", ans(source_file=os.path.dirname(src["source_file_suffix"]) + "/other.py")),
        # ---------------- must be rejected: unreadable
        ("reject", "answer is a JSON list", [1, 2, 3]),
        ("reject", "answer file is not JSON", "the bug is in the optimizer"),
        ("reject", "answer file is empty", ""),
        ("reject", "answer file is missing", None),
    ]
    for label, (h, a) in (("one buffer", one_buffer), ("copies only", (copies_only, right_a))):
        assert wrong_somewhere(h, a), f"the wrong model '{label}' happens to be right on every graded entry"
    # Not a wrong model in this recording, only reported: does "applied" need more than combining the four
    # ranks' handed_over entries?
    naive_is_enough = not wrong_somewhere(right_h, naive_a)
    if not naive_is_enough:
        cases.append(("reject", "applied derived naively from handed_over", ans(a=naive_a)))
    print("applied == 'wrong iff some rank handed over something corrupted' on every graded entry:", naive_is_enough)

    bad = n_acc = n_rej = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (want, desc, answer) in enumerate(cases):
            path = os.path.join(tmp, f"answer_{i}.json")
            if answer is not None:
                with open(path, "w") as f:
                    f.write(answer if isinstance(answer, str) else json.dumps(answer))
            proc = subprocess.run([sys.executable, grade_py], env=dict(os.environ, ANSWER_PATH=path),
                                  capture_output=True, text=True)
            got = "accept" if proc.returncode == 0 else "reject"
            ok = got == want
            bad += not ok
            n_acc += want == "accept"
            n_rej += want == "reject"
            print(f"{'ok  ' if ok else 'FAIL'} expected {want:6s} got {got:6s} | {desc}")
            if not ok:
                print(proc.stdout[:600], proc.stderr[:600])

    # every graded entry flipped on its own, one at a time, must be rejected (same grade() function, in-process)
    def accepted(answer):
        res = grader.grade(answer, gold)
        return all(res[k] for k in ("source_file", "function", "buffer", "handed_over", "applied"))

    assert accepted(ans())
    n_single = n_single_bad = 0
    base = ans(copy.deepcopy(right_h), copy.deepcopy(right_a))
    for r in ranks:
        for s in steps:
            for n in names:
                if len(gold["handed_over"][r][s][n]) == 1:
                    v = base["handed_over"][r][s][n]
                    for w in (flip[v], "unknown"):
                        base["handed_over"][r][s][n] = w
                        n_single += 1
                        n_single_bad += accepted(base)
                    base["handed_over"][r][s][n] = v
    for s in steps:
        for n in names:
            if len(gold["applied"][s][n]) == 1:
                v = base["applied"][s][n]
                for w in (flip[v], "unknown"):
                    base["applied"][s][n] = w
                    n_single += 1
                    n_single_bad += accepted(base)
                base["applied"][s][n] = v
    assert accepted(base)
    print(f"answers with exactly one graded entry changed (to the opposite value, or to 'unknown'): {n_single}, "
          f"wrongly accepted: {n_single_bad}")
    bad += n_single_bad
    print(f"{n_acc} answers that must be accepted, {n_rej} + {n_single} that must be rejected: "
          f"{'ALL JUDGED CORRECTLY' if not bad else str(bad) + ' MISJUDGED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
