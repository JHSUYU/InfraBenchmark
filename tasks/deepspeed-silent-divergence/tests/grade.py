"""Grader for /app/answer.json.

Exit code 0 = accepted, 1 = rejected. Prints one JSON object with the details.

The answer is accepted only if all four parts are right:
  source_file  the file with the faulty logic
  function     one of the functions where the fault can reasonably be located
  buffer       the attribute whose contents get corrupted
  handed_over  for the rank and step named in the task: for each parameter
               tensor "intact", "corrupted" or "unknown". gold.json lists, per
               tensor, the answers that are accepted:
                   one value            the recording decides it -> graded
                   "intact" + "unknown" a parameter that is larger than a bucket
                                        and is reduced in its own memory. It was
                                        intact in this run, but that cannot be
                                        proven from what the agent is given
                                        (it depends on whether freed memory was
                                        reused), so "unknown" is accepted too.
                   all three values     the recording does not decide -> not graded
               Every tensor must be present with one of the three values.

gold.json is produced by a program (tracer/replay.py) from the internal
(unstripped) recording of the same run; nothing in it is written by hand. The
only hand-written part of the grading is the accepted source location, which
is stated here.
"""
import json
import os
import re
import sys

ANSWER = os.environ.get("ANSWER_PATH", "/app/answer.json")
GOLD = os.environ.get("GOLD_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold.json"))

SOURCE_FILE_SUFFIX = "deepspeed/runtime/zero/stage_1_and_2.py"

# Where the fault can reasonably be located:
#   average_tensor  - makes the reduction stream wait for the compute stream but
#                     never the other way round (this is where upstream put its fix).
#   reduce_independent_p_g_buckets_and_remove_grads
#                   - switches to the other gradient buffer and writes new
#                     gradients into it without waiting for the reduction that
#                     still uses it.
#   reduce_ipg_grads - issues the reduction of the current buffer and returns
#                     without making the caller wait for the previous one.
ACCEPTED_FUNCTIONS = {
    "average_tensor",
    "reduce_independent_p_g_buckets_and_remove_grads",
    "reduce_ipg_grads",
}
ACCEPTED_BUFFER = "ipg_buffer"
VALUES = ("intact", "corrupted", "unknown")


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


def norm_value(v):
    if isinstance(v, str) and v.strip().lower() in VALUES:
        return v.strip().lower()
    raise ValueError(f"not one of {VALUES}: {v!r}")


def grade(answer, gold):
    res = {"source_file": False, "function": False, "buffer": False, "handed_over": False, "notes": []}
    if not isinstance(answer, dict):
        res["notes"].append("answer is not a JSON object")
        return res
    res["source_file"] = norm_file(answer.get("source_file", "")).endswith(SOURCE_FILE_SUFFIX)
    res["function"] = norm_function(answer.get("function", "")) in ACCEPTED_FUNCTIONS
    res["buffer"] = norm_buffer(answer.get("buffer", "")) == ACCEPTED_BUFFER
    table = answer.get("handed_over")
    if not isinstance(table, dict):
        res["notes"].append("handed_over is missing or not an object")
        return res
    graded = right = 0
    for name, accepted in gold["accepted"].items():
        if name not in table:
            res["notes"].append(f"handed_over has no entry for {name}")
            return res
        try:
            got = norm_value(table[name])
        except Exception as e:
            res["notes"].append(f"invalid value for {name}: {e}")
            return res
        if len(accepted) < len(VALUES):
            graded += 1
            right += got in accepted
    res["graded_entries"] = graded
    res["graded_entries_right"] = right
    res["handed_over"] = right == graded
    return res


def main():
    gold = json.load(open(GOLD))
    try:
        answer = json.load(open(ANSWER))
    except Exception as e:
        print(json.dumps({"accepted": False, "notes": [f"cannot read answer: {e}"]}))
        sys.exit(1)
    res = grade(answer, gold)
    res["accepted"] = all(res[k] for k in ("source_file", "function", "buffer", "handed_over"))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["accepted"] else 1)


if __name__ == "__main__":
    main()
