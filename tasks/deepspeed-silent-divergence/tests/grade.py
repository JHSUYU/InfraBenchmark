"""Grader for /app/answer.json.

Exit code 0 = accepted, 1 = rejected. Prints one JSON object with the details.

The answer is accepted only if all four parts are right:
  source_file  the file with the faulty logic
  function     one of the functions where the fault can reasonably be located
  buffer       the attribute whose contents get corrupted
  trace_pair   a pair of op records that the gold file lists for that rank

gold.json is produced by a program from the internal (unstripped) recording of
the same run; nothing in it is written by hand except the accepted source
location, which is stated here in the grader.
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


def to_int(x):
    if isinstance(x, bool):
        raise ValueError("bool")
    if isinstance(x, int):
        return x
    if isinstance(x, str) and re.fullmatch(r"\s*-?\d+\s*", x):
        return int(x)
    raise ValueError(f"not an integer: {x!r}")


def grade(answer, gold):
    res = {"source_file": False, "function": False, "buffer": False, "trace_pair": False, "notes": []}
    if not isinstance(answer, dict):
        res["notes"].append("answer is not a JSON object")
        return res
    res["source_file"] = norm_file(answer.get("source_file", "")).endswith(SOURCE_FILE_SUFFIX)
    res["function"] = norm_function(answer.get("function", "")) in ACCEPTED_FUNCTIONS
    res["buffer"] = norm_buffer(answer.get("buffer", "")) == ACCEPTED_BUFFER
    pair = answer.get("trace_pair")
    try:
        rank = str(to_int(pair["rank"]))
        a, b = to_int(pair["first_seq"]), to_int(pair["second_seq"])
    except Exception as e:  # missing or malformed
        res["notes"].append(f"trace_pair malformed: {e}")
        return res
    g = gold["ranks"].get(rank)
    if g is None:
        res["notes"].append(f"no such rank: {rank}")
        return res
    key = [min(a, b), max(a, b)]
    manifested = {tuple(p) for p in g["manifested"]}
    possible = {tuple(p) for p in g["unordered_not_manifested"]}
    if tuple(key) in manifested:
        res["trace_pair"] = True
    elif tuple(key) in possible:
        res["notes"].append("these two operations are not ordered, but in this run the recorded times show "
                            "the later one started after the earlier one finished")
    else:
        res["notes"].append("these two records are not a pair of operations that went wrong in this run")
    return res


def main():
    gold = json.load(open(GOLD))
    try:
        answer = json.load(open(ANSWER))
    except Exception as e:
        print(json.dumps({"accepted": False, "notes": [f"cannot read answer: {e}"]}))
        sys.exit(1)
    res = grade(answer, gold)
    res["accepted"] = all(res[k] for k in ("source_file", "function", "buffer", "trace_pair"))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["accepted"] else 1)


if __name__ == "__main__":
    main()
