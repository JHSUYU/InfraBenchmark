"""Test the grader with answers that must be accepted and answers that must be rejected.

usage: test_grader.py [--task tasks/silent-divergence] [--run runs/v7]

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
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "v7"))
    args = ap.parse_args()
    data = os.path.join(args.task, "environment", "data")
    # nothing but these may be in what the agent sees (e.g. no answer file left by a test run)
    seen = sorted(os.listdir(data))
    assert seen == ["logs", "questions.json", "src", "trace"], f"unexpected files in the agent's data folder: {seen}"
    gold = json.load(open(os.path.join(args.task, "tests", "gold.json")))
    questions = json.load(open(os.path.join(data, "questions.json")))
    strip = lambda qs: [{k: v for k, v in q.items() if k in ("rank", "step", "tensor")} for q in qs]  # noqa: E731
    assert strip(gold["handed_over"]) == questions["handed_over"] and strip(gold["applied"]) == questions["applied"]
    grade_py = os.path.join(args.task, "tests", "grade.py")
    grader = load(grade_py, "grade")
    VALUES = grader.VALUES
    os.environ["APP_DIR"] = data
    solve = load(os.path.join(args.task, "solution", "solve.py"), "solve")
    src = gold["source"]
    good_src = {"source_file": src["source_file_suffix"], "function": src["functions"][0]}
    SETS = ("bad_input_ranks", "bad_output_ranks")
    steps = gold["complete_steps"]
    ranks = sorted({q["rank"] for q in gold["handed_over"]})
    flip = {"intact": "corrupted", "corrupted": "intact", "correct": "wrong", "wrong": "correct",
            "not_recorded": "unknown"}
    n_graded = sum(q["graded"] for kind in ("handed_over", "applied") for q in gold[kind])
    KEYS = ("rank", "step", "tensor")

    def entries(kind, answer_of):
        """one answer entry per question; answer_of(question) -> the value, or a dict of fields"""
        out = []
        for q in gold[kind]:
            a = answer_of(q)
            out.append(dict({k: q[k] for k in KEYS if k in q}, **(a if isinstance(a, dict) else {"value": a})))
        return out

    def right_answer(q, fallback):
        if not q["graded"]:
            return fallback
        return dict(value=q["accepted"][0], **{k: q[k] for k in SETS if k in q})

    def right(kind, fallback="unknown"):
        return entries(kind, lambda q: right_answer(q, fallback))

    def ans(h=None, a=None, **over):
        out = dict(good_src)
        out.update({"handed_over": right("handed_over") if h is None else h,
                    "applied": right("applied") if a is None else a, "explanation": "test"})
        out.update(over)
        return out

    def from_tables(h, a, k, rank_of=lambda r: r, step_of=lambda s: s, complete=steps):
        """answer lists read out of full tables h[rank][step][tensor], a[step][tensor], k[step][tensor][rank]
        (what the owning ranks kept), the way the reference solution does it"""
        def applied_answer(q):
            if q["step"] not in complete:
                return "not_recorded"
            s, n = step_of(q["step"]), q["tensor"]
            if a[s][n] != "wrong":
                return a[s][n]
            return {"value": "wrong", "bad_input_ranks": [r for r in ranks if h[rank_of(r)][s][n] == "corrupted"],
                    "bad_output_ranks": [r for r in ranks if k[s][n].get(rank_of(r)) == "other"]}

        return (entries("handed_over", lambda q: h[rank_of(q["rank"])][step_of(q["step"])][q["tensor"]]
                        if q["step"] in complete else "not_recorded"), entries("applied", applied_answer))

    def is_right(x, q):
        return not q["graded"] or (x["value"] in q["accepted"] and
                                   all(sorted(x.get(k, [])) == q[k] for k in SETS if k in q))

    def wrong_somewhere(h, a):
        """the lists really differ from gold on a graded entry (otherwise they would be a right answer)"""
        return (not all(is_right(x, q) for x, q in zip(h, gold["handed_over"])) or
                not all(is_right(x, q) for x, q in zip(a, gold["applied"])))

    # ---- full tables: the reference solution, and wrong but plausible models
    full_h, full_a, full_k = solve.solve(with_kept=True)
    assert not wrong_somewhere(*from_tables(full_h, full_a, full_k))
    # (1) the reference solution with simpler ideas of where the buckets are collected:
    #     fresh         every bucket has memory of its own - what the library text suggests
    #     previous      every bucket is collected in the memory of the bucket before it
    #     unregistered  the pool gives every freed buffer back at once (NCCL's registration not known)
    #     first_freed   the first buffer of the step is freed like the others (buf_0 not noticed)
    ideas = {m: from_tables(*solve.solve(with_kept=True, memory=m))
             for m in ("fresh", "previous", "unregistered", "first_freed", "lifo", "held")}
    # (2) from the internal trace: only "another parameter's gradient was copied over it" counts as
    #     corruption; results written back by late reductions are ignored
    copies_only = {}
    for r in ranks:
        t = json.load(open(os.path.join(args.run, "buggy_traced", "trace", f"rank{r}.trace.json")))
        reps = replay_rank(t)
        copies_only[r] = {}
        for s in steps:
            d = classify_replay(reps[s])
            copies_only[r][s] = {n: ("corrupted" if d[n]["other_gradient"] else "unknown" if d[n]["unknown"] else
                                     "intact") for n in d}
    copies_only = from_tables(copies_only, full_a, full_k)
    # (3) the steps counted wrongly: every step answered with the tables of the next / the previous step
    later = from_tables(full_h, full_a, full_k, step_of=lambda s: steps[(steps.index(s) + 1) % len(steps)])
    earlier = from_tables(full_h, full_a, full_k, step_of=lambda s: steps[(steps.index(s) - 1) % len(steps)])
    # (4) ranks mixed up
    rotated = from_tables(full_h, full_a, full_k, rank_of=lambda r: ranks[(ranks.index(r) + 1) % len(ranks)])
    # (5) the step that is only partly in the trace taken for a complete one (answered like the step after it)
    all_steps = gold["all_steps"]
    partial = max(s for s in all_steps if s not in steps)
    partly = from_tables(full_h, full_a, full_k, step_of=lambda s: steps[0] if s == partial else s,
                         complete=steps + [partial])
    # (6) the right tables, but the sets of ranks at fault are not worked out (only for task versions whose
    #     gold asks for these sets; version 6 does not)
    has_sets = any(SETS[0] in q for q in gold["applied"])

    def with_sets(make_in, make_out):
        if not has_sets:
            return right("applied")
        return [dict(x, bad_input_ranks=make_in(x), bad_output_ranks=make_out(x)) if x["value"] == "wrong" else x
                for x in right("applied")]
    all_ranks_bad = with_sets(lambda x: list(ranks), lambda x: list(ranks))
    usual_ranks_bad = with_sets(lambda x: [1, 2, 3], lambda x: x["bad_output_ranks"])
    no_sets = [{k: v for k, v in x.items() if k not in SETS} for x in right("applied")]
    # (7) only one of the two ways in which an applied gradient goes wrong is seen
    inputs_only = with_sets(lambda x: x["bad_input_ranks"], lambda x: [])  # "what is kept is always the output"
    outputs_only = with_sets(lambda x: [], lambda x: x["bad_output_ranks"])  # "what goes in is always intact"
    swapped = with_sets(lambda x: x["bad_output_ranks"], lambda x: x["bad_input_ranks"])
    # (8) the mechanism of the PUBLIC bug applied to this recording: the solution of task version 4 (git
    #     48f8163), which knows only "gradient copies are not ordered after the reduction stream". In this
    #     library the compute stream does wait for the reduction stream.
    old_src = subprocess.run(["git", "-C", ROOT, "show", "48f8163:tasks/silent-divergence/solution/solve.py"],
                             capture_output=True, text=True, check=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, "old_solve.py"), "w").write(old_src)
        old = load(os.path.join(tmp, "old_solve.py"), "old_solve")
        try:
            old_h, old_a = old.solve()
            public_bug = from_tables(old_h, old_a, {s: {n: {} for n in full_k[s]} for s in steps})
        except Exception as e:  # its checks of the trace against its model fail
            print("the version-4 solution does not run on this recording:", type(e).__name__, str(e)[:200])
            public_bug = None
    naive_is_enough = all(("wrong" in q["accepted"]) == any(full_h[r][q["step"]][q["tensor"]] == "corrupted" for r in ranks)
                          for q in gold["applied"] if q["graded"] and q["step"] in steps)

    def changed(lst, i, **kv):
        lst = copy.deepcopy(lst)
        if kv:
            lst[i].update(kv)
        else:
            del lst[i]
        return lst

    rh, ra = right("handed_over"), right("applied")
    gi_h = next(i for i, q in enumerate(gold["handed_over"]) if q["graded"] and q["step"] in steps)
    gi_a = next(i for i, q in enumerate(gold["applied"]) if q["graded"] and q["accepted"] == ["correct"])
    cases = [
        # ---------------- must be accepted
        ("accept", "gold values, 'unknown' where the recording does not decide", ans()),
        ("accept", "undecided entries answered 'intact' / 'correct'", ans(right("handed_over", "intact"),
                                                                           right("applied", "correct"))),
        ("accept", "undecided entries answered 'corrupted' / 'wrong' (without sets of ranks)",
         ans(right("handed_over", "corrupted"), right("applied", "wrong"))),
        ("accept", "fault located in the second accepted function", ans(function=src["functions"][1])),
        ("accept", "decorated spellings: absolute path, Class.method(), capitals, numbers as strings",
         {"source_file": "/app/src/" + src["source_file_suffix"], "function": "SomeClass." + src["functions"][0] + "()",
          "handed_over": [dict(x, rank=str(x["rank"]), step=f" {x['step']} ", value=x["value"].upper()) for x in rh],
          "applied": [dict(x, step=str(x["step"]), **{k: [str(r) for r in x[k]][::-1] for k in SETS if k in x})
                      for x in ra]}),
        ("accept", "extra entries that were not asked, a repeated entry with the same content, other order, "
                   "empty sets of ranks on entries that are not 'wrong'",
         ans(rh[::-1] + [rh[0], {"rank": 0, "step": 1, "tensor": "nothing", "value": "corrupted"}],
             [dict(x, bad_input_ranks=[], bad_output_ranks=[]) if x["value"] != "wrong" else x for x in ra] +
             [{"step": 0, "tensor": "blocks.9.x", "value": "wrong"}])),
        # ---------------- must be rejected: wrong values
        ("reject", "everything 'intact' / 'correct' (nothing went wrong)",
         ans(entries("handed_over", lambda q: "intact"), entries("applied", lambda q: "correct"))),
        ("reject", "everything 'corrupted' / 'wrong' with all ranks at fault",
         ans(entries("handed_over", lambda q: "corrupted"),
             entries("applied", lambda q: {"value": "wrong", "bad_input_ranks": list(ranks),
                                           "bad_output_ranks": list(ranks)}))),
        ("reject", "everything 'unknown'",
         ans(entries("handed_over", lambda q: "unknown"), entries("applied", lambda q: "unknown"))),
        ("reject", "everything 'not_recorded'",
         ans(entries("handed_over", lambda q: "not_recorded"), entries("applied", lambda q: "not_recorded"))),
        ("reject", "right, except that the steps outside the trace are answered 'unknown'",
         ans([dict(x, value="unknown") if x["value"] == "not_recorded" else x for x in rh],
             [dict(x, value="unknown") if x["value"] == "not_recorded" else x for x in ra])),
        ("reject", "the step that is only partly in the trace taken for a complete one", ans(*partly)),
        ("reject", "wrong model: every bucket in memory of its own, as the code seems to say", ans(*ideas["fresh"])),
        ("reject", "wrong model: every bucket in the memory of the bucket before", ans(*ideas["previous"])),
        ("reject", "wrong model: every freed buffer is given back at once", ans(*ideas["unregistered"])),
        ("reject", "wrong model: the first buffer of the step is freed like the others", ans(*ideas["first_freed"])),
        ("reject", "wrong model: only gradients copied over each other count", ans(*copies_only)),
        ("reject", "every step answered with the values of the next step", ans(*later)),
        ("reject", "every step answered with the values of the previous step", ans(*earlier)),
        ("reject", "ranks mixed up (rotated)", ans(*rotated)),
        ("reject", "gold values inverted", ans([dict(x, value=flip.get(x["value"], x["value"])) for x in rh],
                                                [dict(x, value=flip.get(x["value"], x["value"])) for x in ra])),
        # ---------------- must be rejected: malformed
        ("reject", "one asked handed_over entry missing", ans(h=changed(rh, gi_h))),
        ("reject", "one asked applied entry missing", ans(a=changed(ra, gi_a))),
        ("reject", "an undecided entry missing", ans(h=changed(rh, next(
            i for i, q in enumerate(gold["handed_over"]) if not q["graded"])))),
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
        ("reject", "right values, wrong function (step)", ans(function="step")),
        ("reject", "right values, but the function where the PUBLIC bug was (correct in this library)",
         ans(function=src["functions_not_accepted_examples"][0])),
        ("reject", "right values, wrong function (the caller that allocates the buffers)",
         ans(function=src["functions_not_accepted_examples"][1])),
        ("reject", "right values, wrong file", ans(source_file=os.path.dirname(src["source_file_suffix"]) + "/other.py")),
        # ---------------- must be rejected: unreadable
        ("reject", "answer is a JSON list", [1, 2, 3]),
        ("reject", "answer file is not JSON", "the bug is in the optimizer"),
        ("reject", "answer file is empty", ""),
        ("reject", "answer file is missing", None),
    ]
    if has_sets:
        cases += [
            ("reject", "right values, but no sets of ranks", ans(a=no_sets)),
            ("reject", "right values, both sets always all four ranks", ans(a=all_ranks_bad)),
            ("reject", "right values, bad_input_ranks always [1, 2, 3] (the most frequent set)", ans(a=usual_ranks_bad)),
            ("reject", "right values, bad_output_ranks always empty (the kept data taken for the output)",
             ans(a=inputs_only)),
            ("reject", "right values, bad_input_ranks always empty (the inputs taken for intact)", ans(a=outputs_only)),
            ("reject", "right values, the two sets swapped", ans(a=swapped)),
        ]
    models = (("memory of its own per bucket", ideas["fresh"]), ("memory of the bucket before", ideas["previous"]),
              ("freed buffers given back at once", ideas["unregistered"]),
              ("first buffer freed like the others", ideas["first_freed"]),

              ("copies only", copies_only), ("next step", later),
              ("previous step", earlier), ("ranks rotated", rotated), ("partial step taken as complete", partly),
              )
    if has_sets:
        models += (("no sets of ranks", (rh, no_sets)), ("all ranks bad", (rh, all_ranks_bad)),
                   ("inputs of ranks 1-3 bad", (rh, usual_ranks_bad)), ("outputs never bad", (rh, inputs_only)),
                   ("inputs never bad", (rh, outputs_only)), ("sets swapped", (rh, swapped)))
    if public_bug is not None:
        models += (("mechanism of the public bug (solution of version 4)", public_bug),)
        cases.append(("reject", "the mechanism of the public bug applied to this recording (solution of version 4)",
                      ans(*public_bug)))
        cases.append(("reject", "the same, with the function where the public bug was",
                      ans(*public_bug, function=src["functions_not_accepted_examples"][0])))
    for label, (h, a) in models:
        assert wrong_somewhere(h, a), f"the wrong answer '{label}' happens to be right on every graded entry"
    # Ideas that differ from the real pool only in WHICH of several free blocks is handed out, or in how long a
    # block stays reserved: the graded entries do not depend on that (the reference solution tries every
    # choice), so these may well be right everywhere. Reported, not asserted.
    models += (("last freed block handed out first", ideas["lifo"]), ("in-place blocks reserved all step", ideas["held"]))
    print("applied is 'wrong' exactly when some rank handed over something corrupted, on every asked graded entry:",
          naive_is_enough)

    def n_right(h, a):
        res = grader.grade(ans(h, a), gold)
        return (res["handed_over_graded_entries_right"] or 0) + (res["applied_graded_entries_right"] or 0)

    print(f"graded entries: {n_graded}. Right on them: all intact/correct "
          f"{n_right(entries('handed_over', lambda q: 'intact'), entries('applied', lambda q: 'correct'))}, "
          f"all corrupted/wrong(all ranks) "
          f"{n_right(entries('handed_over', lambda q: 'corrupted'), entries('applied', lambda q: {'value': 'wrong', 'bad_input_ranks': list(ranks), 'bad_output_ranks': list(ranks)}))}; "
          + ", ".join(f"{label} {n_right(h, a)}" for label, (h, a) in models))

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
        return all(res[k] for k in ("source_file", "function", "handed_over", "applied"))

    assert accepted(ans())
    n_single = n_single_bad = 0
    for kind, base in (("handed_over", rh), ("applied", ra)):
        for i, q in enumerate(gold[kind]):
            if not q["graded"]:
                continue
            for w in VALUES[kind]:
                if w not in q["accepted"]:  # every other allowed value
                    n_single += 1
                    n_single_bad += accepted(ans(**{kind[0]: changed(base, i, value=w,
                                                                     **{k: q.get(k, []) for k in SETS})}))
            for k in SETS:
                if k in q:  # the right value with another set of ranks
                    b = q[k]
                    for other in (b[1:], b[:-1], sorted(set(b) | {next(r for r in ranks if r not in b)})
                                  if len(b) < len(ranks) else b[:1], [r for r in ranks if r not in b]):
                        if other != b:
                            n_single += 1
                            n_single_bad += accepted(ans(**{kind[0]: changed(base, i, **{k: other})}))
    print(f"answers with exactly one graded entry changed (another allowed value, or another set of ranks): {n_single}, "
          f"wrongly accepted: {n_single_bad}")
    bad += n_single_bad
    assert sorted(os.listdir(data)) == seen, "the test left a file in the agent's data folder"
    print(f"{n_acc} answers that must be accepted, {n_rej} + {n_single} that must be rejected: "
          f"{'ALL JUDGED CORRECTLY' if not bad else str(bad) + ' MISJUDGED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
