"""Grade a pilot answer of task 2 (version 11) entry by entry: the grader's verdict, and per listed entry the gold
value and the answer. usage: score_z3.py TASK_DIR ANSWER_JSON"""
import json
import os
import subprocess
import sys

task, ans_path = sys.argv[1], sys.argv[2]
gold_path = os.path.join(task, "tests", "gold.json")
gold, ans = json.load(open(gold_path)), json.load(open(ans_path))
env = dict(os.environ, ANSWER_PATH=ans_path, GOLD_PATH=gold_path)
out = subprocess.run([sys.executable, "-I", os.path.join(task, "tests", "grade.py")], env=env, capture_output=True,
                     text=True)
res = json.loads(out.stdout)
print("accepted:", res["accepted"], "| graded right", res.get("graded_right"), "/", res.get("graded_total"),
      "| file ok", res.get("source_file_ok"), "| function ok", res.get("function_ok"))
print("answer:", ans.get("source_file"), ans.get("function"))
for t, keys in (("local_gradient", ("rank", "step", "tensor")), ("applied", ("step", "tensor"))):
    for g in gold[t]:
        k = tuple(g[x] for x in keys)
        a = next((e.get("value") for e in ans.get(t, []) if tuple(e.get(x) for x in keys) == k), None)
        mark = "" if not g["graded"] else ("OK" if a in g["accepted"] else "<-- WRONG")
        print(f"  {t:15s} {str(k):45s} gold {g['accepted'] if g['graded'] else 'ungraded'} answer {a} {mark}")
