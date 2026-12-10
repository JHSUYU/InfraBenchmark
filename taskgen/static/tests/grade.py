"""Grader for /app/answer.json.

Exit code 0 = accepted, 1 = rejected. Prints one JSON object with the details.

The answer is accepted only if all five parts are right:
  source_file  the file with the faulty logic
  function     one of the functions where the fault can reasonably be located
  buffer       the attribute whose contents get corrupted
  handed_over  for every listed {rank, step, tensor}: "intact", "corrupted" or
               "unknown"
  applied      for every listed {step, tensor}: "correct", "wrong" or "unknown"

gold.json lists the entries of /app/questions.json and, per entry, the answers
that are accepted:
    one value          the recording decides it -> graded
    all three values   the recording does not decide -> not graded
Every listed entry must be present exactly once (or several times with the same
value) with one of the three allowed values. Entries that are not listed are
ignored.

gold.json is produced by a program (tracer/replay.py) from the internal
(unstripped) recording of the same run. The accepted source location is listed
in gold.json under "source"; it is the hand-written part of the grading (see
taskgen/build_task.py for the reasons).
"""
import json
import os
import re
import sys

ANSWER = os.environ.get("ANSWER_PATH", "/app/answer.json")
GOLD = os.environ.get("GOLD_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold.json"))

VALUES = {"handed_over": ("intact", "corrupted", "unknown"), "applied": ("correct", "wrong", "unknown")}


def norm_function(s):
    s = str(s).strip().strip("`").strip()
    s = re.sub(r"\(.*\)$", "", s)  # drop "(...)"
    return s.split(".")[-1].strip()


def norm_buffer(s):
    s = str(s).strip().strip("`").strip()
    s = re.sub(r"\[.*$", "", s)  # drop "[index]"
    return s.split(".")[-1].strip()


def norm_file(s):
    return str(s).strip().strip("`").strip().replace("\\", "/")


def as_int(x):
    """3, "3", " 03 " -> 3; anything else -> None"""
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, str) and re.fullmatch(r"\s*\d+\s*", x):
        return int(x)
    return None


def collect(kind, entries, res):
    """The answer's list for one table -> {(rank, step, tensor) or (step, tensor): set of values given}.
    None if it is not a list of objects."""
    if not isinstance(entries, list):
        res["notes"].append(f"{kind}: missing or not a list")
        return None
    out = {}
    for e in entries:
        if not isinstance(e, dict):
            res["notes"].append(f"{kind}: an entry is not an object")
            return None
        key = (as_int(e.get("step")), str(e.get("tensor", "")).strip())
        if kind == "handed_over":
            key = (as_int(e.get("rank")),) + key
        v = e.get("value")
        out.setdefault(key, set()).add(v.strip().lower() if isinstance(v, str) else None)
    return out


def grade(answer, gold):
    res = {"source_file": False, "function": False, "buffer": False, "handed_over": False, "applied": False,
           "notes": []}
    if not isinstance(answer, dict):
        res["notes"].append("answer is not a JSON object")
        return res
    src = gold["source"]
    res["source_file"] = norm_file(answer.get("source_file", "")).endswith(src["source_file_suffix"])
    res["function"] = norm_function(answer.get("function", "")) in src["functions"]
    res["buffer"] = norm_buffer(answer.get("buffer", "")) == src["buffer"]

    for kind in ("handed_over", "applied"):
        res[kind + "_graded_entries"] = res[kind + "_graded_entries_right"] = None
        given = collect(kind, answer.get(kind), res)
        if given is None:
            continue
        graded = right = 0
        ok = True
        for q in gold[kind]:
            key = (q["step"], q["tensor"])
            if kind == "handed_over":
                key = (q["rank"],) + key
            values = given.get(key, set())
            if len(values) != 1 or next(iter(values)) not in VALUES[kind]:
                res["notes"].append(f"{kind}: missing, invalid or contradictory value for {key}: {sorted(map(str, values))}")
                ok = False
                break
            if len(q["accepted"]) < len(VALUES[kind]):
                graded += 1
                right += next(iter(values)) in q["accepted"]
        if ok:
            res[kind + "_graded_entries"] = graded
            res[kind + "_graded_entries_right"] = right
            res[kind] = graded == right
    return res


def main():
    gold = json.load(open(GOLD))
    try:
        answer = json.load(open(ANSWER))
    except Exception as e:
        print(json.dumps({"accepted": False, "notes": [f"cannot read answer: {e}"]}))
        sys.exit(1)
    res = grade(answer, gold)
    res["notes"] = res["notes"][:5]
    res["accepted"] = all(res[k] for k in ("source_file", "function", "buffer", "handed_over", "applied"))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["accepted"] else 1)


if __name__ == "__main__":
    main()
