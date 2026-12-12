"""Reference solution: derives the answers from /app only (solver/solve.py)."""
import os, runpy, sys
sys.argv = sys.argv[:1]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solver", "solve.py"), run_name="__main__")
