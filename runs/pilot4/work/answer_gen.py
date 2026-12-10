"""Generate answers for questions.json from the race analysis."""
import json
import sys
import analyze

Q = json.load(open("/tmp/claude-15537507/s/242905464494/scratchpad/pilot4/app/questions.json"))
res = analyze.main()
RECORDED = {2, 3, 4, 5, 6, 7}


def handed(rank, step, tensor):
    if step not in RECORDED:
        return "not_recorded", None
    st, why = res[(rank, step)][0][tensor]
    return {"fine": "intact", "bad": "corrupted", "amb": "unknown"}[st], why


def applied(step, tensor):
    if step not in RECORDED:
        return "not_recorded", None, None
    stats = {r: res[(r, step)][0][tensor][0] for r in range(4)}
    posts = {r: res[(r, step)][1][tensor][0] for r in range(4) if tensor in res[(r, step)][1]}
    bad = sorted(r for r, s in stats.items() if s == "bad")
    amb = sorted(r for r, s in stats.items() if s == "amb")
    pbad = sorted(r for r, s in posts.items() if s == "bad")
    pamb = sorted(r for r, s in posts.items() if s == "amb")
    info = dict(contrib=stats, post=posts)
    if bad or pbad:
        decided = not amb and not pamb
        return "wrong", bad, dict(info, decided_bad_ranks=decided)
    if amb or pamb:
        return "unknown", None, info
    return "correct", None, info


if __name__ == "__main__":
    out_h, out_a = [], []
    for q in Q["handed_over"]:
        v, why = handed(q["rank"], q["step"], q["tensor"])
        out_h.append(dict(q, value=v))
        print("H", q["rank"], q["step"], f"{q['tensor']:30s}", v)
        if v == "unknown" or "-v" in sys.argv:
            for w in (why or []):
                print("      ", w)
    for q in Q["applied"]:
        v, bad, info = applied(q["step"], q["tensor"])
        e = dict(q, value=v)
        if v == "wrong":
            e["bad_ranks"] = bad
        out_a.append(e)
        print("A", q["step"], f"{q['tensor']:30s}", v, bad, info)
    json.dump(dict(handed_over=out_h, applied=out_a), open("answers_raw.json", "w"), indent=1)
