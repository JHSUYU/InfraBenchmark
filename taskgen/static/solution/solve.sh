#!/bin/bash
# Reference solution. Uses only what the agent can see under /app.
python3 "$(dirname "$0")/solve.py" --rank @RANK@ --step @STEP@
