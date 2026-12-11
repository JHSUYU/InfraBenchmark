"""Grade the reference answer of a built task, then every single-change mutation of it (each graded entry set to
each other value, the function or the file replaced): the reference must be accepted, every mutation rejected.

usage: mutate_check.py TASK_DIR ANSWER_JSON
"""
import copy
import json
import os
import subprocess
import sys
import tempfile

task, answer_path = sys.argv[1], sys.argv[2]
gold_path = os.path.join(task, "tests", "gold.json")
gold = json.load(open(gold_path))
ans = json.load(open(answer_path))
VALUES = ("correct", "wrong", "unknown")


def grade(a):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(a, f)
    env = dict(os.environ, ANSWER_PATH=f.name, GOLD_PATH=gold_path)
    out = subprocess.run([sys.executable, "-I", os.path.join(task, "tests", "grade.py")], env=env,
                         capture_output=True, text=True)
    os.unlink(f.name)
    return json.loads(out.stdout)


r = grade(ans)
print("reference:", "accepted" if r["accepted"] else "REJECTED", f'{r["graded_right"]}/{r["graded_total"]}')
tables = [t for t in gold if isinstance(gold[t], list) and gold[t] and isinstance(gold[t][0], dict)
          and "graded" in gold[t][0]]
muts = []
for t in tables:
    for i, g in enumerate(gold[t]):
        if not g["graded"]:
            continue
        for v in VALUES:
            if v != ans[t][i]["value"]:
                m = copy.deepcopy(ans)
                m[t][i]["value"] = v
                muts.append((f"{t}[{i}]={v}", m))
m = copy.deepcopy(ans)
m["function"] = "backward"
muts.append(("function=backward", m))
m = copy.deepcopy(ans)
m["source_file"] = os.path.join(os.path.dirname(m["source_file"]), "engine.py")
assert m["source_file"] != ans["source_file"]
muts.append(("source_file changed", m))
accepted = [name for name, m in muts if grade(m)["accepted"]]
print(f"mutations: {len(muts)}, accepted: {len(accepted)}", accepted)
