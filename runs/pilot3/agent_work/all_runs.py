import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot3/work')
from replay import classify
from collections import Counter
for r in range(4):
    for s in range(1, 8):
        res, det, b = classify(r, s)
        c = Counter(res.values())
        bad = [p for p in res if res[p] != 'intact']
        print(r, s, dict(c), ' '.join(p + ('*' if res[p] == 'unknown' else '') for p in bad))
