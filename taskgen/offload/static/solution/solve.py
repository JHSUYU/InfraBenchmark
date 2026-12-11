"""Reference solution. Reads only files the agent can see (under /app). Standard library only.

usage: solve.py                       writes /app/answer.json
       solve.py --dump-all FILE       every entry of the three tables (used by the task authors to cross-check)
       solve.py --gap US              threshold for "simultaneous" (default 50)

Part 1 (source), from src/deepspeed/runtime/zero/stage_1_and_2.py:

  * With the optimizer on the CPU and gradient accumulation, every parameter of this rank's partition keeps the
    sum of its (averaged) gradients of the earlier micro-batches of the step in host memory
    (self.accumulated_grads_in_cpu). async_accumulate_grad_in_cpu_via_gpu() adds it to the new gradient:
    accumulate_gradients() copies the host sum into a staging buffer on the GPU and adds that to the gradient;
    copy_gradients_to_cpu() copies the result back to the host sum (not at the last micro-batch).
  * The staging buffer is allocated (torch.empty, exactly numel(p) elements) on a stream of its own
    (self.offload_copy_stream), and the copy runs there; the add runs on the reduction stream and waits for the
    copy (wait_stream). The buffer is kept in self.offload_staging - until the next parameter's buffer is
    assigned to that attribute. Then the old buffer goes back to PyTorch's memory pool at once (nobody told the
    pool that the reduction stream still uses it: no record_stream), and memory of the copy stream's pool can be
    handed out again on the copy stream right away. The add of the earlier parameter sits behind the gradient
    averaging (NCCL) on the reduction stream, while the later copies run immediately: a later parameter whose
    staging buffer is given (part of) that memory overwrites what the earlier add has not read yet.
  * Because the old buffer is released only after the new one has been allocated, the very next parameter never
    gets its memory; which later one does follows from the pool's rules (staging_memory() below).
  * At the last micro-batch of a step every parameter's add is followed by update_overflow_tracker_for_param_grad(),
    which reads a GPU value on the host (a host wait on the reduction stream) before the next parameter is handled:
    no overtaking there. But what was added there is the host sum of the earlier micro-batches, which can already be
    wrong.
  * micro_step_id starts at 0 and backward() increments it before the gradients are produced, so in the very first
    micro-batch of the run accumulate_gradients() already runs (micro_step_id 1) - with host sums that are still the
    zeros they were created with. Whatever another parameter's copy put there is zeros as well: no harm. step()
    sets micro_step_id to -1, so in later steps micro-batch 0 adds nothing.
  * An overwrite can cover any part of a parameter's staging buffer (the start, the end, the middle). What matters
    for a rank is the part of a parameter it owns (the optimizer partition), which for a parameter that crosses a
    partition border is not the whole parameter.

Part 2: which trace op is which parameter. The gradients reach the reduction in buckets (as in
reduce_independent_p_g_buckets_and_remove_grads); in each bucket reduce_ipg_grads handles the parameters in the
order they arrived, and only those of this rank's partition get the copy / add / copy-back. Copy durations
(big tensors take tens of microseconds, small ones about one) are checked against the sizes.
"""
import argparse
import bisect
import collections
import json
import os
import re
import sys

APP = os.environ.get("APP_DIR", "/app")
GAP_US = 50.0
# src/model.py
VOCAB, DIM, HIDDEN, CONTEXT = 4096, 256, (768, 1280, 512, 1536, 1024, 640), 32
ZERO, OK, BAD, UNK = 0, 1, 2, 3


def model_parameters():
    """(name, number of elements) in model.parameters() order."""
    ps = [("pos", CONTEXT * DIM), ("out_bias", VOCAB), ("tok.weight", VOCAB * DIM)]
    for k, hid in enumerate(HIDDEN):
        b = f"blocks.{k}."
        ps += [(b + "ln1.weight", DIM), (b + "ln1.bias", DIM), (b + "attn.in_proj_weight", 3 * DIM * DIM),
               (b + "attn.in_proj_bias", 3 * DIM), (b + "attn.out_proj.weight", DIM * DIM),
               (b + "attn.out_proj.bias", DIM), (b + "ln2.weight", DIM), (b + "ln2.bias", DIM),
               (b + "fc1.weight", hid * DIM), (b + "fc1.bias", hid), (b + "fc2.weight", DIM * hid),
               (b + "fc2.bias", DIM)]
    return ps + [("ln_f.weight", DIM), ("ln_f.bias", DIM)]


def backward_order(norm_weight_first=True):
    """Order in which the gradients are complete during backward (Linear: bias before weight; LayerNorm: weight
    before bias; tok.weight is used by the embedding and the output projection, so it comes last).

    The switch exists only so that the task authors can try the one order the trace cannot rule out (a
    LayerNorm's weight and bias have the same size, so their copies take the same time)."""
    def ln(w, b):
        return [w, b] if norm_weight_first else [b, w]

    names = ["out_bias"] + ln("ln_f.weight", "ln_f.bias")
    for k in reversed(range(len(HIDDEN))):
        b = f"blocks.{k}."
        names += [b + "fc2.bias", b + "fc2.weight", b + "fc1.bias", b + "fc1.weight"] + \
            ln(b + "ln2.weight", b + "ln2.bias") + \
            [b + "attn.out_proj.bias", b + "attn.out_proj.weight", b + "attn.in_proj_bias", b + "attn.in_proj_weight"] + \
            ln(b + "ln1.weight", b + "ln1.bias")
    return names + ["pos", "tok.weight"]


def partition_slices(world):
    """{rank: {name: (first element, number of elements)}}: who owns which elements."""
    params = model_parameters()
    total = sum(n for _, n in params)
    total += (-total) % (2 * world)  # padded to a multiple of 2 * world elements
    psize = total // world
    out, cur = {r: {} for r in range(world)}, 0
    for name, n in params:
        for r in range(world):
            lo, hi = max(cur, r * psize), min(cur + n, (r + 1) * psize)
            if lo < hi:
                out[r][name] = (lo - cur, hi - lo)
        cur += n
    return out


def handling_order(bucket_size, rank, world, norm_weight_first=True):
    """The parameters of this rank's partition in the order reduce_ipg_grads handles them in one micro-batch."""
    size = dict(model_parameters())
    mine = partition_slices(world)[rank]
    buckets, cur, elems = [], [], 0
    for name in backward_order(norm_weight_first):
        if elems + size[name] > bucket_size:
            buckets.append(cur)
            cur, elems = [], 0
        cur.append(name)
        elems += size[name]
    buckets.append(cur)
    return [n for b in buckets for n in b if n in mine]


def config():
    lines = open(os.path.join(APP, "logs", "run_b.log")).read().splitlines()
    c = lines[0]
    return {"bucket": int(re.search(r"reduce_bucket_size=(\d+)", c).group(1)),
            "world": int(re.search(r"world_size=(\d+)", c).group(1)),
            "accum": int(re.search(r"gradient_accumulation_steps=(\d+)", c).group(1)),
            "steps": sum(bool(re.match(r"step \d+ ", x)) for x in lines)}


def load(rank):
    with open(os.path.join(APP, "trace", f"rank{rank}.jsonl")) as f:
        return [json.loads(line) for line in f]


def happens_before(recs):
    """-> {seq of an op: {stream: highest seq on that stream that is guaranteed to have finished before the op
    starts}}"""
    clocks, events, snap = collections.defaultdict(dict), {}, {}

    def merge(dst, src):
        for k, v in src.items():
            if dst.get(k, -1) < v:
                dst[k] = v

    for r in recs:
        t = r["type"]
        if t in ("op", "event_wait", "event_record") and r["stream"] not in clocks:
            clocks[r["stream"]] = dict(clocks.get("host", {}))
        if t == "op":
            snap[r["seq"]] = dict(clocks[r["stream"]])
            clocks[r["stream"]][r["stream"]] = r["seq"]
        elif t == "event_record":
            events[r["event"]] = dict(clocks[r["stream"]])
        elif t == "event_wait":
            merge(clocks[r["stream"]], events.get(r["event"], {}))
        elif t in ("sync_stream", "sync_event", "sync_device"):
            if t == "sync_stream":
                done = dict(clocks[r["stream"]])
            elif t == "sync_event":
                done = dict(events.get(r["event"], {}))
            else:
                done = {}
                for c in list(clocks.values()):
                    merge(done, c)
            clocks["host"]
            for c in clocks.values():
                merge(c, done)
    return snap


def accumulations(recs, order, cfg):
    """-> list of micro-batches with an accumulation: (global micro-batch index, [(param, copy op, add op), ...])"""
    ops = [r for r in recs if r["type"] == "op"]
    h2d_streams = collections.Counter(r["stream"] for r in ops if r["kernels"] and r["kernels"][0].startswith("Memcpy HtoD"))
    only_h2d = [s for s in h2d_streams if all(r["kernels"] and r["kernels"][0].startswith("Memcpy HtoD")
                                              for r in ops if r["stream"] == s)]
    assert len(only_h2d) == 1, only_h2d
    copy_stream = only_h2d[0]
    copies = [r for r in ops if r["stream"] == copy_stream]
    pairs = []
    for c in copies:
        nxt = next(r for r in ops if r["seq"] > c["seq"] and r["stream"] != copy_stream)
        assert nxt["name"] == "aten::add_", nxt
        pairs.append((c, nxt))
    n = len(order)
    accum, steps = cfg["accum"], cfg["steps"]
    micro_with_add = list(range(accum)) + [s * accum + m for s in range(1, steps) for m in range(1, accum)]
    assert len(pairs) == n * len(micro_with_add), (len(pairs), n, len(micro_with_add))
    size = dict(model_parameters())
    out = []
    for i, m in enumerate(micro_with_add):
        group = [(order[k],) + pairs[i * n + k] for k in range(n)]
        for p, c, _ in group:  # big tensors take tens of microseconds to copy, small ones about one
            assert (c["t_end_us"] - c["t_start_us"] > 8) == (size[p] > 10000), (p, c)
        out.append((m, group))
    return out, copy_stream


# ------------------------------------------------------------------ PyTorch's CUDA memory pool (2.2.2)
# c10/cuda/CUDACachingAllocator.cpp, for ONE stream (the copy stream: nothing else allocates on it)
K_MIN_BLOCK, K_SMALL_SIZE, K_SMALL_BUFFER, K_LARGE_BUFFER, K_MIN_LARGE_ALLOC, K_ROUND_LARGE = \
    512, 1 << 20, 2 << 20, 20 << 20, 10 << 20, 2 << 20


class Pool:
    """Segments obtained from cudaMalloc; each a list of blocks [offset, size, allocated]. Free blocks are found
    by best fit: smallest size, then lowest address. The relative addresses of different segments are not known
    (seg_rank gives one assumed order)."""

    def __init__(self, seg_rank):
        self.segs = []  # [pool name, [[offset, size, allocated], ...]]
        self.seg_rank = seg_rank
        self.ties = 0

    def choose(self, size, pool):
        """The free block to use: the smallest one that is large enough, then the lowest address."""
        best = None
        for si, (pl, blocks) in enumerate(self.segs):
            if pl != pool:
                continue
            for bi, (off, sz, used) in enumerate(blocks):
                if not used and sz >= size:
                    key = (sz, self.seg_rank(si), off)
                    if best is not None and best[0][0] == sz and best[1] != si:
                        self.ties += 1  # equal sizes in two segments: decided by their unknown addresses
                    if best is None or key < best[0]:
                        best = (key, si, bi)
        return best

    def alloc(self, nbytes):
        size = K_MIN_BLOCK if nbytes < K_MIN_BLOCK else -(-nbytes // K_MIN_BLOCK) * K_MIN_BLOCK
        pool = "small" if size <= K_SMALL_SIZE else "large"
        best = self.choose(size, pool)
        if best is None:
            seg = K_SMALL_BUFFER if pool == "small" else (K_LARGE_BUFFER if size < K_MIN_LARGE_ALLOC else
                                                          -(-size // K_ROUND_LARGE) * K_ROUND_LARGE)
            self.segs.append([pool, [[0, seg, False]]])
            si, bi = len(self.segs) - 1, 0
        else:
            _, si, bi = best
        blocks = self.segs[si][1]
        off, sz, _ = blocks[bi]
        rest = sz - size
        if (rest >= K_MIN_BLOCK) if pool == "small" else (rest > K_SMALL_SIZE):
            blocks[bi:bi + 1] = [[off, size, True], [off + size, rest, False]]
        else:
            blocks[bi][2] = True
        return (si, off, blocks[bi][1])

    def free(self, where):
        si, off, _ = where
        blocks = self.segs[si][1]
        bi = next(i for i, b in enumerate(blocks) if b[0] == off)
        blocks[bi][2] = False
        if bi + 1 < len(blocks) and not blocks[bi + 1][2]:  # merge with the free neighbours
            blocks[bi][1] += blocks[bi + 1][1]
            del blocks[bi + 1]
        if bi > 0 and not blocks[bi - 1][2]:
            blocks[bi - 1][1] += blocks[bi][1]
            del blocks[bi]


def staging_memory(sequence, seg_order=None):
    """sequence: the parameters, in the order their staging buffers are allocated (all micro-batches of the run).
    A staging buffer is released when the next one has been allocated (the attribute is assigned the new one).
    -> list of (segment, offset, bytes) per entry, number of ties decided by an assumed segment order."""
    size = dict(model_parameters())
    pool = Pool((lambda si: si) if seg_order is None else (lambda si: seg_order.index(si)))
    out, prev = [], None
    for p in sequence:
        where = pool.alloc(4 * size[p])
        if prev is not None:
            pool.free(prev)
        out.append((where[0], where[1], 4 * size[p]))
        prev = where
    return out, pool.ties, len(pool.segs)


# ------------------------------------------------------------------ run-length labels of a tensor's elements
def rl_slice(runs, lo, hi):
    return [(max(a, lo) - lo, min(b, hi) - lo, v) for a, b, v in runs if a < hi and b > lo]


def rl_combine(r1, r2, f):
    """Two labellings of the same [0, L) -> elementwise f."""
    pts = sorted({x for a, b, _ in r1 + r2 for x in (a, b)})
    out = []
    for a, b in zip(pts, pts[1:]):
        v1 = next(v for x, y, v in r1 if x <= a < y)
        v2 = next(v for x, y, v in r2 if x <= a < y)
        v = f(v1, v2)
        if out and out[-1][2] == v and out[-1][1] == a:
            out[-1] = (out[-1][0], b, v)
        else:
            out.append((a, b, v))
    return out


def rl_put(runs, lo, part):
    """runs with [lo, lo + len(part)) replaced by part (given from 0)."""
    hi = lo + part[-1][1]
    out = [(a, min(b, lo), v) for a, b, v in runs if a < lo] + [(a + lo, b + lo, v) for a, b, v in part] + \
          [(max(a, hi), b, v) for a, b, v in runs if b > hi]
    return sorted(out)


def sources(group, j, mem, snap, gap_us, copy_stream):
    """For the add of the j-th parameter of a micro-batch: [(first element, end element, {(param, shift)})] over its
    elements: element i of what the add read was element i + shift of that parameter's copy."""
    size = dict(model_parameters())
    p, c, a = group[j]
    seg, off, nb = mem[j]
    segs = [[0, size[p], {(p, 0)}]]
    reduction = a["stream"]
    for k in range(j + 1, len(group)):
        q, w, _ = group[k]
        qseg, qoff, qnb = mem[k]
        if qseg != seg or qoff >= off + nb or qoff + qnb <= off:
            continue
        if snap[a["seq"]].get(copy_stream, -1) >= w["seq"]:
            kind = "before"
        elif snap[w["seq"]].get(reduction, -1) >= a["seq"]:
            kind = "after"
        elif w["t_end_us"] + gap_us <= a["t_start_us"]:
            kind = "before"
        elif w["t_start_us"] >= a["t_end_us"] + gap_us:
            kind = "after"
        else:
            kind = "race"
        if kind == "after":
            continue
        lo, hi = (max(qoff, off) - off) // 4, (min(qoff + qnb, off + nb) - off) // 4
        lab = (q, (off - qoff) // 4)
        new = []
        for x0, x1, src in segs:
            if x1 <= lo or x0 >= hi:
                new.append([x0, x1, src])
                continue
            if x0 < lo:
                new.append([x0, lo, src])
            new.append([max(x0, lo), min(x1, hi), {lab} if kind == "before" else src | {lab}])
            if x1 > hi:
                new.append([hi, x1, src])
        segs = new
    return segs


def solve_rank(rank, cfg, gap_us, norm_weight_first, seg_order=None):
    world, accum, steps = cfg["world"], cfg["accum"], cfg["steps"]
    size = dict(model_parameters())
    parts = partition_slices(world)
    recs = load(rank)
    order = handling_order(cfg["bucket"], rank, world, norm_weight_first)
    acc, copy_stream = accumulations(recs, order, cfg)
    mem_all, ties, n_segs = staging_memory([p for _, group in acc for p, _, _ in group], seg_order)
    snap = happens_before(recs)
    owned = {p: (a, a + k) for p, (a, k) in parts[rank].items()}
    state = {p: [(0, size[p], ZERO)] for p in owned}
    kept, handed = {}, {}
    by_micro, mem_of = {}, {}
    i = 0
    for m, group in acc:
        by_micro[m] = group
        mem_of[m] = mem_all[i:i + len(group)]
        i += len(group)
    for m in range(steps * accum):
        step, micro = divmod(m, accum)
        new = {}
        group = by_micro.get(m)
        for p in owned:
            if group is None:
                new[p] = [(0, size[p], OK)]
                continue
            j = [g[0] for g in group].index(p)
            runs = []
            for lo, hi, srcs in sources(group, j, mem_of[m], snap, gap_us, copy_stream):
                mine = rl_slice(state[p], lo, hi)
                outs = None
                for q, shift in srcs:
                    if q == p and shift == 0:
                        o = [(x, y, OK if v in (ZERO, OK) else v) for x, y, v in mine]
                    else:
                        other = rl_slice(state[q], lo + shift, hi + shift) if q in state else [(0, hi - lo, None)]
                        o = rl_combine(mine, other, lambda u, w: OK if (u == ZERO and w == ZERO) else BAD)
                    outs = o if outs is None else rl_combine(outs, o, lambda u, w: u if u == w else UNK)
                runs = rl_put(runs, lo, outs) if runs else [(x + lo, y + lo, v) for x, y, v in outs]
            new[p] = runs
        lab = {}
        for p, (a, b) in owned.items():
            vs = {v for _, _, v in rl_slice(new[p], a, b)}
            lab[p] = "wrong" if BAD in vs else "unknown" if UNK in vs else "correct"
        if micro < accum - 1:
            state = new
            for p in owned:
                kept[(rank, step, micro, p)] = lab[p]
        else:
            for p in owned:
                handed[(rank, step, p)] = lab[p]
    return kept, handed, ties, n_segs


def solve(gap_us=GAP_US, norm_weight_first=True):
    """Every rank; where the staging memory depends on the unknown order of segment addresses (a tie between
    equal-sized free blocks in two segments), every order is tried and entries that differ become unknown."""
    import itertools
    cfg = config()
    world, accum, steps = cfg["world"], cfg["accum"], cfg["steps"]
    names = [n for n, _ in model_parameters()]
    kept, handed = {}, {}
    for rank in range(world):
        k, h, ties, n_segs = solve_rank(rank, cfg, gap_us, norm_weight_first)
        if ties:
            for perm in itertools.permutations(range(n_segs)):
                k2, h2, _, _ = solve_rank(rank, cfg, gap_us, norm_weight_first, list(perm))
                k = {x: (v if k2[x] == v else "unknown") for x, v in k.items()}
                h = {x: (v if h2[x] == v else "unknown") for x, v in h.items()}
        kept.update(k)
        handed.update(h)
    applied = {}
    for step in range(steps):
        for p in names:
            vs = [handed[(r, step, p)] for r in range(world) if (r, step, p) in handed]
            applied[(step, p)] = "wrong" if "wrong" in vs else "unknown" if "unknown" in vs else "correct"
    return kept, handed, applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-all")
    ap.add_argument("--gap", type=float, default=GAP_US)
    args = ap.parse_args()
    kept, handed, applied = solve(args.gap)
    if args.dump_all:
        json.dump({"kept": [list(k) + [v] for k, v in kept.items()],
                   "handed_over": [list(k) + [v] for k, v in handed.items()],
                   "applied": [list(k) + [v] for k, v in applied.items()]}, open(args.dump_all, "w"))
        return
    q = json.load(open(os.path.join(APP, "questions.json")))
    ans = {
        "source_file": "deepspeed/runtime/zero/stage_1_and_2.py",
        "function": "accumulate_gradients",
        "kept": [dict(e, value=kept.get((e["rank"], e["step"], e["micro_batch"], e["tensor"]), "unknown"))
                 for e in q["kept"]],
        "handed_over": [dict(e, value=handed.get((e["rank"], e["step"], e["tensor"]), "unknown"))
                        for e in q["handed_over"]],
        "applied": [dict(e, value=applied[(e["step"], e["tensor"])]) for e in q["applied"]],
        "explanation": "The host-to-GPU copy of the kept gradient sum into the shared scratch buffer runs on a stream "
                       "of its own; nothing makes it wait for the add of the previous parameter, which still reads "
                       "the buffer behind the averaging on the reduction stream.",
    }
    json.dump(ans, open(os.path.join(APP, "answer.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
