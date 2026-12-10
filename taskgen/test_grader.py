"""Test the grader with answers that must be accepted and answers that must be rejected.

usage: test_grader.py [--task tasks/silent-divergence] [--run runs/v4]

The answers are built from the gold file, from the internal trace of the real run and from the reference
solution run with deliberately wrong assumptions (so that each one is wrong, or right, for a known
reason). The named cases are graded by running tests/grade.py exactly as the verifier does; the
"one graded entry changed" cases are graded by calling the same grade() function in this process.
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
    data = os.path.join(args.task, "environment", "data")
    # nothing but these may be in what the agent sees (e.g. no answer file left by a test run)
    seen = sorted(os.listdir(data))
    assert seen == ["logs", "questions.json", "src", "trace"], f"unexpected files in the agent's data folder: {seen}"
    gold = json.load(open(os.path.join(args.task, "tests", "gold.json")))
    questions = json.load(open(os.path.join(data, "questions.json")))
    strip = lambda qs: [{k: v for k, v in q.items() if k != "accepted"} for q in qs]  # noqa: E731
    assert strip(gold["handed_over"]) == questions["handed_over"] and strip(gold["applied"]) == questions["applied"]
    grade_py = os.path.join(args.task, "tests", "grade.py")
    grader = load(grade_py, "grade")
    os.environ["APP_DIR"] = data
    solve = load(os.path.join(args.task, "solution", "solve.py"), "solve")
    src = gold["source"]
    good_src = {"source_file": src["source_file_suffix"], "function": src["functions"][0], "buffer": src["buffer"]}
    steps = gold["complete_steps"]
    ranks = sorted({q["rank"] for q in gold["handed_over"]})
    flip = {"intact": "corrupted", "corrupted": "intact", "correct": "wrong", "wrong": "correct"}
    n_graded = sum(len(q["accepted"]) == 1 for kind in ("handed_over", "applied") for q in gold[kind])

    def entries(kind, value):
        """one answer entry per question; value(question) -> the value to give"""
        return [dict({k: v for k, v in q.items() if k != "accepted"}, value=value(q)) for q in gold[kind]]

    def right(kind, fallback="unknown"):
        return entries(kind, lambda q: q["accepted"][0] if len(q["accepted"]) == 1 else fallback)

    def ans(h=None, a=None, **over):
        out = dict(good_src)
        out.update({"handed_over": right("handed_over") if h is None else h,
                    "applied": right("applied") if a is None else a, "explanation": "test"})
        out.update(over)
        return out

    def from_tables(h, a, rank_of=lambda r: r, step_of=lambda s: s):
        """answer lists read out of full tables h[rank][step][tensor], a[step][tensor]"""
        return (entries("handed_over", lambda q: h[rank_of(q["rank"])][step_of(q["step"])][q["tensor"]]),
                entries("applied", lambda q: a[step_of(q["step"])][q["tensor"]]))

    def wrong_somewhere(h, a):
        """the lists really differ from gold on a graded entry (otherwise they would be a right answer)"""
        return (any(x["value"] not in q["accepted"] for x, q in zip(h, gold["handed_over"])) or
                any(x["value"] not in q["accepted"] for x, q in zip(a, gold["applied"])))

    # ---- full tables: the reference solution, and wrong but plausible models
    full_h, full_a = solve.solve()
    assert not wrong_somewhere(*from_tables(full_h, full_a))
    # (1) the reference solution with a wrong assumption: one gradient buffer instead of two alternating ones
    one_buffer = from_tables(*solve.solve(same_buffer=True))
    # (2) from the internal trace: only "another parameter's gradient was copied over it" counts as
    #     corruption; divisions and results written back by late reductions are ignored
    copies_only = {}
    for r in ranks:
        t = json.load(open(os.path.join(args.run, "buggy_traced", "trace", f"rank{r}.trace.json")))
        reps = replay_rank(t)
        copies_only[r] = {}
        for s in steps:
            d = classify_replay(reps[s])
            copies_only[r][s] = {n: ("corrupted" if d[n]["other_gradient"] else "unknown" if d[n]["unknown"] else
                                     "intact") for n in d}
    copies_only = from_tables(copies_only, full_a)[0]
    # (3) the steps counted wrongly: every step answered with the tables of the next / the previous step
    later = from_tables(full_h, full_a, step_of=lambda s: steps[(steps.index(s) + 1) % len(steps)])
    earlier = from_tables(full_h, full_a, step_of=lambda s: steps[(steps.index(s) - 1) % len(steps)])
    # (4) ranks mixed up
    rotated = from_tables(full_h, full_a, rank_of=lambda r: ranks[(ranks.index(r) + 1) % len(ranks)])
    # (5) "applied" derived from the asked handed_over entries is not possible (other ranks are not asked);
    #     from the full tables: wrong iff some rank handed over something corrupted
    naive_a = entries("applied", lambda q: (
        "wrong" if any(full_h[r][q["step"]][q["tensor"]] == "corrupted" for r in ranks) else
        "unknown" if any(full_h[r][q["step"]][q["tensor"]] == "unknown" for r in ranks) else "correct"))
    naive_is_enough = not wrong_somewhere(right("handed_over"), naive_a)

    def changed(lst, i, **kv):
        lst = copy.deepcopy(lst)
        if kv:
            lst[i].update(kv)
        else:
            del lst[i]
        return lst

    rh, ra = right("handed_over"), right("applied")
    gi_h = next(i for i, q in enumerate(gold["handed_over"]) if len(q["accepted"]) == 1)
    gi_a = next(i for i, q in enumerate(gold["applied"]) if len(q["accepted"]) == 1)
    cases = [
        # ---------------- must be accepted
        ("accept", "gold values, 'unknown' where the recording does not decide", ans()),
        ("accept", "undecided entries answered 'intact' / 'correct'", ans(right("handed_over", "intact"),
                                                                           right("applied", "correct"))),
        ("accept", "undecided entries answered 'corrupted' / 'wrong'", ans(right("handed_over", "corrupted"),
                                                                            right("applied", "wrong"))),
        ("accept", "fault located in the second accepted function", ans(function=src["functions"][1])),
        ("accept", "fault located in the third accepted function", ans(function=src["functions"][2])),
        ("accept", "decorated spellings: absolute path, Class.method(), self.attr[index], capitals, numbers as strings",
         {"source_file": "/app/src/" + src["source_file_suffix"], "function": "SomeClass." + src["functions"][0] + "()",
          "buffer": "self." + src["buffer"] + "[self.index]",
          "handed_over": [dict(x, rank=str(x["rank"]), step=f" {x['step']} ", value=x["value"].upper()) for x in rh],
          "applied": [dict(x, step=str(x["step"])) for x in ra]}),
        ("accept", "extra entries that were not asked, a repeated entry with the same value, other order",
         ans(rh[::-1] + [rh[0], {"rank": 0, "step": 1, "tensor": "pos", "value": "corrupted"}],
             ra + [{"step": 0, "tensor": "blocks.9.x", "value": "wrong"}])),
        # ---------------- must be rejected: wrong values
        ("reject", "everything 'intact' / 'correct' (nothing went wrong)",
         ans(entries("handed_over", lambda q: "intact"), entries("applied", lambda q: "correct"))),
        ("reject", "everything 'corrupted' / 'wrong'",
         ans(entries("handed_over", lambda q: "corrupted"), entries("applied", lambda q: "wrong"))),
        ("reject", "everything 'unknown'",
         ans(entries("handed_over", lambda q: "unknown"), entries("applied", lambda q: "unknown"))),
        ("reject", "right handed_over, everything in applied 'wrong'", ans(a=entries("applied", lambda q: "wrong"))),
        ("reject", "right applied, everything in handed_over 'corrupted'",
         ans(h=entries("handed_over", lambda q: "corrupted"))),
        ("reject", "wrong model: one gradient buffer instead of two alternating ones", ans(*one_buffer)),
        ("reject", "wrong model: only gradients copied over each other count (handed_over)", ans(h=copies_only)),
        ("reject", "every step answered with the values of the next step", ans(*later)),
        ("reject", "every step answered with the values of the previous step", ans(*earlier)),
        ("reject", "ranks mixed up (rotated)", ans(h=rotated[0])),
        ("reject", "gold values inverted", ans([dict(x, value=flip.get(x["value"], x["value"])) for x in rh],
                                                [dict(x, value=flip.get(x["value"], x["value"])) for x in ra])),
        # ---------------- must be rejected: malformed
        ("reject", "one asked handed_over entry missing", ans(h=changed(rh, gi_h))),
        ("reject", "one asked applied entry missing", ans(a=changed(ra, gi_a))),
        ("reject", "an undecided entry missing", ans(h=changed(rh, next(
            i for i, q in enumerate(gold["handed_over"]) if len(q["accepted"]) == 3)))),
        ("reject", "one entry given twice with different values",
         ans(h=rh + [dict(rh[gi_h], value=flip[rh[gi_h]["value"]])])),
        ("reject", "a handed_over value from the other table's vocabulary", ans(h=changed(rh, gi_h, value="wrong"))),
        ("reject", "an applied value from the other table's vocabulary", ans(a=changed(ra, gi_a, value="intact"))),
        ("reject", "a number as value", ans(a=changed(ra, gi_a, value=1))),
        ("reject", "an entry without rank", ans(h=[{k: v for k, v in x.items() if k != "rank"} if i == gi_h else x
                                                    for i, x in enumerate(rh)])),
        ("reject", "applied missing", {**good_src, "handed_over": rh}),
        ("reject", "handed_over missing", {**good_src, "applied": ra}),
        ("reject", "tables given as nested objects instead of lists",
         ans({str(r): {str(s): t for s, t in v.items()} for r, v in full_h.items()},
             {str(s): t for s, t in full_a.items()})),
        # ---------------- must be rejected: wrong source location with the right values
        ("reject", "right values, wrong function (backward)", ans(function="backward")),
        ("reject", "right values, wrong function (a real name of the library before renaming, or a neighbour)",
         ans(function="average_tensor") if "average_tensor" not in src["functions"] else ans(function="allreduce_bucket")),
        ("reject", "right values, wrong buffer", ans(buffer="grads")),
        ("reject", "right values, wrong file", ans(source_file=os.path.dirname(src["source_file_suffix"]) + "/other.py")),
        # ---------------- must be rejected: unreadable
        ("reject", "answer is a JSON list", [1, 2, 3]),
        ("reject", "answer file is not JSON", "the bug is in the optimizer"),
        ("reject", "answer file is empty", ""),
        ("reject", "answer file is missing", None),
    ]
    for label, (h, a) in (("one buffer", one_buffer), ("copies only", (copies_only, ra)), ("next step", later),
                          ("previous step", earlier), ("ranks rotated", (rotated[0], ra))):
        assert wrong_somewhere(h, a), f"the wrong answer '{label}' happens to be right on every graded entry"
    print("applied == 'wrong iff some rank handed over something corrupted' on every asked graded entry:",
          naive_is_enough)

    def n_right(h, a):
        res = grader.grade(ans(h, a), gold)
        return (res["handed_over_graded_entries_right"] or 0) + (res["applied_graded_entries_right"] or 0)

    print(f"graded entries: {n_graded}. Right by chance-like answers: all intact/correct "
          f"{n_right(entries('handed_over', lambda q: 'intact'), entries('applied', lambda q: 'correct'))}, "
          f"all corrupted/wrong {n_right(entries('handed_over', lambda q: 'corrupted'), entries('applied', lambda q: 'wrong'))}; "
          f"wrong models: one buffer {n_right(*one_buffer)}, copies only {n_right(copies_only, ra)}, "
          f"next step {n_right(*later)}, previous step {n_right(*earlier)}, ranks rotated {n_right(rotated[0], ra)}")

    bad = n_acc = n_rej = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (want, desc, answer) in enumerate(cases):
            path = os.path.join(tmp, f"answer_{i}.json")
            if answer is not None:
                with open(path, "w") as f:
                    f.write(answer if isinstance(answer, str) else json.dumps(answer))
            proc = subprocess.run([sys.executable, "-B", grade_py], env=dict(os.environ, ANSWER_PATH=path),
                                  capture_output=True, text=True)
            got = "accept" if proc.returncode == 0 else "reject"
            ok = got == want
            bad += not ok
            n_acc += want == "accept"
            n_rej += want == "reject"
            print(f"{'ok  ' if ok else 'FAIL'} expected {want:6s} got {got:6s} | {desc}")
            if not ok:
                print(proc.stdout[:600], proc.stderr[:600])

    # every graded entry changed on its own, one at a time, must be rejected (same grade() function, in-process)
    def accepted(answer):
        res = grader.grade(answer, gold)
        return all(res[k] for k in ("source_file", "function", "buffer", "handed_over", "applied"))

    assert accepted(ans())
    n_single = n_single_bad = 0
    for kind, base in (("handed_over", rh), ("applied", ra)):
        for i, q in enumerate(gold[kind]):
            if len(q["accepted"]) == 1:
                for w in (flip[q["accepted"][0]], "unknown"):
                    n_single += 1
                    n_single_bad += accepted(ans(**{kind[0]: changed(base, i, value=w)}))
    print(f"answers with exactly one graded entry changed (to the opposite value, or to 'unknown'): {n_single}, "
          f"wrongly accepted: {n_single_bad}")
    bad += n_single_bad
    assert sorted(os.listdir(data)) == seen, "the test left a file in the agent's data folder"
    print(f"{n_acc} answers that must be accepted, {n_rej} + {n_single} that must be rejected: "
          f"{'ALL JUDGED CORRECTLY' if not bad else str(bad) + ' MISJUDGED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
