"""Grader for /app/answer.json.

Exit code 0 = accepted, 1 = rejected. Prints one JSON object with the details.

The answer is accepted only if all parts are right:
  source_file  the file with the faulty logic
  function     one of the functions where the fault can reasonably be located
  kept         for every listed {rank, step, micro_batch, tensor}: "correct", "wrong" or "unknown"
  handed_over  for every listed {rank, step, tensor}: "correct", "wrong" or "unknown"
  applied      for every listed {step, tensor}: "correct", "wrong" or "unknown"

gold.json lists the entries of /app/questions.json and, per entry,
    accepted   the values that are right
    graded     false if the recording does not decide the entry: then any allowed value is taken
Every listed entry must be present exactly once (or several times with the same value) with one of the allowed
values. Entries that are not listed are ignored.

gold.json is produced by a program (tracer/replay_offload.py) from the internal (unstripped) recording of the
same run. The accepted source location is listed in gold.json under "source".
"""
import json
import os
import re
import sys

ANSWER = os.environ.get("ANSWER_PATH", "/app/answer.json")
GOLD = os.environ.get("GOLD_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold.json"))
VALUES = ("correct", "wrong", "unknown")
KEYS = {"kept": ("rank", "step", "micro_batch", "tensor"), "handed_over": ("rank", "step", "tensor"),
        "applied": ("step", "tensor")}


def norm_function(s):
    s = str(s).strip().strip("`").strip()
    s = re.sub(r"\(.*\)$", "", s)
    return s.split(".")[-1].strip()


def norm_file(s):
    return str(s).strip().strip("`").strip().replace("\\", "/")


def as_int(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, str) and re.fullmatch(r"\s*\d+\s*", x):
        return int(x)
    return None


def key_of(kind, e):
    out = []
    for k in KEYS[kind]:
        v = e.get(k)
        if k == "tensor":
            if not isinstance(v, str):
                return None
            out.append(v.strip())
        else:
            v = as_int(v)
            if v is None:
                return None
            out.append(v)
    return tuple(out)


def main():
    res = {"accepted": False, "notes": []}
    try:
        gold = json.load(open(GOLD))
        ans = json.load(open(ANSWER))
        assert isinstance(ans, dict)
    except Exception as e:  # noqa: BLE001
        res["notes"].append(f"cannot read answer: {e!r}")
        print(json.dumps(res, indent=1))
        return 1
    src = gold["source"]
    f_ok = norm_file(ans.get("source_file", "")).endswith(src["source_file_suffix"])
    fn_ok = norm_function(ans.get("function", "")) in src["functions"]
    res["source_file_ok"], res["function_ok"] = f_ok, fn_ok
    all_ok = f_ok and fn_ok
    for kind in KEYS:
        given = {}
        entries = ans.get(kind)
        if not isinstance(entries, list):
            res["notes"].append(f"{kind}: missing or not a list")
            all_ok = False
            continue
        for e in entries:
            if not isinstance(e, dict):
                continue
            k = key_of(kind, e)
            if k is None:
                continue
            v = str(e.get("value", "")).strip().lower()
            given.setdefault(k, set()).add(v)
        right = wrong = 0
        details = []
        for g in gold[kind]:
            k = tuple(g[x] for x in KEYS[kind])
            vs = given.get(k)
            if not vs or len(vs) != 1 or next(iter(vs)) not in VALUES:
                ok = False
                why = "missing" if not vs else "ambiguous or not allowed"
            else:
                v = next(iter(vs))
                ok = (not g["graded"]) or v in g["accepted"]
                why = v
            if g["graded"]:
                right += ok
                wrong += not ok
            elif not ok:
                wrong += 1
            details.append([list(k), why, ok])
        res[kind] = {"right": right, "wrong": wrong, "entries": details}
        all_ok = all_ok and wrong == 0
    res["graded_right"] = sum(res[k]["right"] for k in KEYS if k in res)
    res["graded_total"] = sum(sum(g["graded"] for g in gold[k]) for k in KEYS)
    res["accepted"] = bool(all_ok)
    print(json.dumps(res, indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
