"""Grader for /app/answer.json.

Exit code 0 = accepted, 1 = rejected. Prints one JSON object with the details.

The answer is accepted only if all five parts are right:
  source_file  the file with the faulty logic
  function     one of the functions where the fault can reasonably be located
  buffer       the attribute whose contents get corrupted
  handed_over  for every rank, every training step that is completely contained
               in the trace and every parameter tensor: "intact", "corrupted" or
               "unknown"
  applied      for every such step and every tensor: "correct", "wrong" or
               "unknown"

gold.json lists, per entry, the answers that are accepted:
    one value              the recording decides it -> graded
    two values (one of     a parameter that is larger than a bucket and is
    them "unknown")        reduced in its own memory. It was fine in this run,
                           but that cannot be proven from what the agent is
                           given (it depends on whether freed memory was
                           reused), so "unknown" is accepted too.
    all three values       the recording does not decide -> not graded
Every required entry must be present with one of the three allowed values.
Entries for other steps (e.g. the step that is only partly in the trace) are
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


def lookup(obj, key):
    """obj[key] where the key may be given as a string or as a number ("3", 3, "03" are the same)."""
    if not isinstance(obj, dict):
        return None
    for k, v in obj.items():
        if re.fullmatch(r"\s*\d+\s*", str(k)) and int(k) == int(key):
            return v
    return None


def grade_table(kind, table, expected, res):
    """expected: {tensor: [accepted values]}. -> (graded, right) or None if malformed."""
    if not isinstance(table, dict):
        res["notes"].append(f"{kind}: an entry for a rank/step is missing or not an object")
        return None
    graded = right = 0
    for name, accepted in expected.items():
        v = table.get(name)
        if not (isinstance(v, str) and v.strip().lower() in VALUES[kind]):
            res["notes"].append(f"{kind}: missing or invalid value for {name}: {v!r}")
            return None
        if len(accepted) < len(VALUES[kind]):
            graded += 1
            right += v.strip().lower() in accepted
    return graded, right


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
        totals, ok = [0, 0], True
        tables = []
        if kind == "handed_over":
            for rank, steps in gold["handed_over"].items():
                for step, expected in steps.items():
                    tables.append((lookup(lookup(answer.get(kind), rank), step), expected))
        else:
            for step, expected in gold["applied"].items():
                tables.append((lookup(answer.get(kind), step), expected))
        for table, expected in tables:
            got = grade_table(kind, table, expected, res)
            if got is None:
                ok = False
                break
            totals[0] += got[0]
            totals[1] += got[1]
        res[kind + "_graded_entries"] = totals[0] if ok else None
        res[kind + "_graded_entries_right"] = totals[1] if ok else None
        res[kind] = ok and totals[0] == totals[1]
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
