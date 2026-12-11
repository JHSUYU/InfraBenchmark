#!/bin/bash
# Verifier: runs the grader on /app/answer.json. Needs no network.
mkdir -p /logs/verifier
python3 /tests/grade.py > /logs/verifier/grade_output.txt 2>&1
status=$?
cat /logs/verifier/grade_output.txt
if [ $status -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
