"""Task 2 fairness study (internal tags): for every gather of a non-persistent parameter, which memory it got.
Rebuild the pool (buffers kept by free_param with their event; taken LIFO by the next gather of that size if the
event has completed) and check that the visible trace decides every event.query():
  - the event's completion time = end of the last GPU op on its stream submitted before the event record
    (from the trace), or the record time if the stream was idle;
  - the moment of the query ~ host submit time of the gather op that follows (take happens right before it).
Prints how many queries were decided with a margin >= GAP, and whether the simulated choice matches the real
memory the gather wrote to."""
import collections, json, sys
path, gap = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
recs = json.load(open(path))["records"]
ops = [r for r in recs if r["type"] == "op"]
last_on_stream = {}  # stream -> end time of the last op submitted so far (in seq order)
ev_done = {}  # event record seq -> completion time
pool = collections.defaultdict(list)  # numel bytes -> [(range, event done time, param, seq)]
stats = collections.Counter()
margins = []
examples = []
gathers = {"nccl::all_gather_into_tensor", "aten::cat"}
seen_range = {}
for r in recs:
    if r["type"] == "op":
        takes = (r["name"] == "nccl::all_gather_into_tensor" and any(":1247:all_gather_coalesced" in w for w in r["where"])) \
            or (r["name"] == "aten::cat" and any(":720:wait" in w for w in r["where"]))
        if takes and r.get("op_param") and r["writes"]:
            w = tuple(r["writes"][0])
            size = w[2]
            cands = pool.get(size, [])
            # the real choice: a kept buffer with the same memory
            real = next((i for i, c in enumerate(cands) if c[0][:2] == w[:2]), None)
            t_q = r["t_submit_us"]
            if cands:
                # simulate: newest first, take the first whose event is done
                sim, undecided = None, False
                for i in range(len(cands) - 1, -1, -1):
                    done_t = cands[i][1]
                    if done_t is not None:
                        margins.append(t_q - done_t)
                    if done_t is None or done_t + gap <= t_q:
                        sim = i
                        if i < len(cands) - 1:
                            stats["skipped_newer_not_done"] += 1
                        break
                    if done_t < t_q + gap:
                        undecided = True
                        break
                stats["take_with_candidates"] += 1
                if undecided:
                    stats["query_undecided"] += 1
                elif sim == real:
                    stats["sim_matches_real"] += 1
                else:
                    stats["sim_differs"] += 1
                    if len(examples) < 5:
                        examples.append((r["seq"], r["op_param"], size, real, sim, [(c[2], c[1]) for c in cands], t_q))
                if real is not None:
                    del cands[real]
            else:
                stats["take_without_candidates"] += 1
        for st in (r["stream"],):
            last_on_stream[st] = max(last_on_stream.get(st, 0), r["t_end_us"])
    elif r["type"] == "event_record" and r.get("pool_param"):
        done = last_on_stream.get(r["stream"])
        rng = tuple(r["pool_range"]) if r.get("pool_range") else None
        if rng:
            pool[rng[2]].append((rng, done, r["pool_param"], r["seq"]))
            stats["kept"] += 1
print(dict(stats))
neg = sorted(m for m in margins if m < 0)
pos = sorted(m for m in margins if m >= 0)
print("  query minus event-done margins: not done", len(neg), "closest", neg[-3:], "| done", len(pos), "closest", pos[:3])
for e in examples:
    print("  differs:", e)
