"""Design study (not shipped), task 2: what if free_param re-records ONE event per parameter (created once) instead of
a new event per release? A kept buffer's event then reflects the parameter's LATEST release. Count the gathers
where the choice from the pool differs from the per-release rule (internal tags of runs/z3d)."""
import collections, json, sys
path, gap = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
recs = json.load(open(path))["records"]
last_on_stream = {}
pools = {"per_release": collections.defaultdict(list), "shared": collections.defaultdict(list)}
latest = {}  # param -> done time of its latest release
stats = collections.Counter()
diffs = []


def choose(cands, t_q, done_of):
    for i in range(len(cands) - 1, -1, -1):
        d = done_of(cands[i])
        if d is None or d + gap <= t_q:
            return i, False
        if d < t_q + gap:
            return i, True
    return None, False


for r in recs:
    if r["type"] == "op":
        takes = (r["name"] == "nccl::all_gather_into_tensor" and any(":1247:all_gather_coalesced" in w for w in r["where"])) \
            or (r["name"] == "aten::cat" and any(":720:wait" in w for w in r["where"]))
        if takes and r.get("op_param") and r["writes"]:
            size = r["writes"][0][2]
            t_q = r["t_submit_us"]
            a = pools["per_release"][size]
            b = pools["shared"][size]
            ia, ua = choose(a, t_q, lambda c: c[1])
            ib, ub = choose(b, t_q, lambda c: latest[c[2]])
            ka = a[ia][0] if ia is not None else None
            kb = b[ib][0] if ib is not None else None
            stats["takes"] += 1
            if ua or ub:
                stats["undecided"] += 1
            if ka != kb:
                stats["differ"] += 1
                diffs.append((r["seq"], r["op_param"], size, a[ia][2] if ia is not None else None,
                              b[ib][2] if ib is not None else None))
            if ia is not None:
                del a[ia]
            if ib is not None:
                del b[ib]
            # both pools now diverge in content: keep them separately (new buffers get a fresh id)
        last_on_stream[r["stream"]] = max(last_on_stream.get(r["stream"], 0), r["t_end_us"])
    elif r["type"] == "event_record" and r.get("pool_param"):
        done = last_on_stream.get(r["stream"])
        rng = tuple(r["pool_range"]) if r.get("pool_range") else None
        if rng:
            p = r["pool_param"]
            latest[p] = done
            pools["per_release"][rng[2]].append((rng, done, p))
            pools["shared"][rng[2]].append((rng, done, p))
print(dict(stats))
for d in diffs[:15]:
    print("  differs: seq %s gather %s size %s per_release took buffer of %s, shared-event took %s" % d)
