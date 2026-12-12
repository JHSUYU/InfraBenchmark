"""Version 12: per rank, copied gradients whose answer is the same under every starting layout (z3k_naive.VARIANTS)
and how many of those the wrong beliefs (at_swap, no_bufs) get wrong. usage: z3k_robust.py RUN"""
import collections, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from z3k_naive import analyse  # noqa: E402
run = sys.argv[1]
tot = collections.Counter()
for rank in range(4):
    out, nd, nw = analyse(run, rank)
    c = collections.Counter()
    for k, v in out.items():
        robust = v["gold"] == v["real"] == v["real_init_big"] == v["real_init_high"]
        c["robust" if robust else "layout-dependent"] += 1
        if robust:
            c[f"robust gold={v['gold']}"] += 1
            c[f"robust at_swap wrong (gold={v['gold']})"] += v["at_swap"] != v["gold"]
            c[f"robust no_bufs wrong (gold={v['gold']})"] += v["no_bufs"] != v["gold"]
            c["robust both wrong"] += v["at_swap"] != v["gold"] and v["no_bufs"] != v["gold"]
    print(rank, dict(c))
    tot.update(c)
print("all", dict(tot))
