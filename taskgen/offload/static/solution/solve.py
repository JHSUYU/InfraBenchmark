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
    (self.offload_copy_stream), and the copy runs there; the reduction stream waits for the copy (wait_stream),
    adds the new gradient INTO the staging buffer, and the gradient's .data is pointed at it; copy_gradients_to_cpu()
    then copies the staging buffer (the new sum) back to the host, and at the last micro-batch the optimizer's copy
    (async_inplace_copy_grad_to_fp32_buffer_from_gpu) reads it. Nothing tells PyTorch's memory pool that the
    reduction stream still reads the buffer (no record_stream): once it is released, its memory can be handed out
    again on the copy stream at once. The reduction stream sits behind the gradient averaging (NCCL), while later
    copies run immediately, so a later copy can overwrite a staging buffer before its add or before its copy back;
    and an earlier parameter's add, which writes its staging buffer, can add into memory that a later copy has
    already filled.
  * When is a staging buffer released? After the copy back, the gradient attribute is cleared (clear_grad_attribute)
    - but that does not release it: reduce_independent_p_g_buckets_and_remove_grads put the same gradient tensor
    object into self.grads_in_ipg_bucket, and its .data is now the staging buffer. That list is only replaced at
    the end of reduce_ipg_grads. So all staging buffers of a bucket stay allocated until the bucket is done; only
    the next buckets' buffers can be given their memory, following the pool's rules (staging_memory() below).
  * backward() itself, before any gradient exists, starts the copies of the host sums of the parameters whose
    gradients come first: the last ones of this rank's partition, in reverse order, while their whole sizes fit
    into one bucket (prefetch_list() below). Not in the very first micro-batch of the run: the host sums do not
    exist yet, so the loop stops at once. accumulate_gradients() takes these buffers out of the dict
    prefetched_staging, so they are released with their bucket - except the last one of the loop: backward()'s
    loop variable `staging` still refers to it until backward() returns. The last bucket of a micro-batch is
    reduced after that (the engine calls the epilogue after backward()), so only that bucket can get its memory.
  * At the last micro-batch of a step the buffer is held longer: set_norm_for_param_grad_in_gpu stores a view of
    the rank's part of it in self.norm_for_param_grads (the norms are taken together in step(), for clipping), and
    only step() empties that dict at its end (reset_cpu_buffers). So at the last micro-batch no buffer of the step
    is released before the step is over: nothing can overwrite them, although copy_grads_in_partition no longer
    checks for inf/nan there in fp32 (that check was a host synchronisation per parameter).
  * Gradient clipping (gradient_clipping in the log's configuration line): step() divides every gradient by
    (global norm + 1e-6) / clip when that is above 1. The global norm is made of the norms of every rank's part of
    every tensor (complete_grad_norm_calculation_for_cpu_offload, all-reduced). One wrong sum on any rank makes it
    wrong, and then - if the run clipped (the log's grad_norm is the global norm it computed) - every tensor's
    update of that step is scaled by a wrong factor.
  * micro_step_id starts at 0 and backward() increments it before the gradients are produced, so in the very first
    micro-batch of the run accumulate_gradients() already runs (micro_step_id 1) - with host sums that are still the
    zeros they were created with. Whatever another parameter's copy put there is zeros as well: no harm. step()
    sets micro_step_id to -1, so in later steps micro-batch 0 adds nothing.
  * An overwrite can cover any part of a parameter's staging buffer (the start, the end, the middle). What matters
    for a rank is the part of a parameter it owns (the optimizer partition), which for a parameter that crosses a
    partition border is not the whole parameter.

Part 2: which trace op is which parameter. The gradients reach the reduction in buckets (as in
reduce_independent_p_g_buckets_and_remove_grads); in each bucket reduce_ipg_grads handles the parameters in the
order they arrived, and only those of this rank's partition get the copy / add / copy-back. In a micro-batch the
prefetched copies come first (right after the copy stream's wait at the start of backward), then each other copy
right before its add. Copy durations (big tensors take tens of microseconds, small ones about one) are checked
against the sizes.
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


def buckets(bucket_size, rank, world, norm_weight_first=True):
    """The parameters of this rank's partition, bucket by bucket, in the order reduce_ipg_grads handles them in one
    micro-batch (buckets without a parameter of this rank are left out)."""
    size = dict(model_parameters())
    mine = partition_slices(world)[rank]
    out, cur, elems = [], [], 0
    for name in backward_order(norm_weight_first):
        if elems + size[name] > bucket_size:
            out.append(cur)
            cur, elems = [], 0
        cur.append(name)
        elems += size[name]
    out.append(cur)
    return [b for b in ([n for n in b if n in mine] for b in out) if b]


def handling_order(bucket_size, rank, world, norm_weight_first=True):
    return [n for b in buckets(bucket_size, rank, world, norm_weight_first) for n in b]


def last_bucket_after_backward(bucket_size, rank, world, norm_weight_first=True):
    """True if this rank's last bucket is the one left over when backward ends: it is reduced by the epilogue
    (overlapping_partition_gradients_reduce_epilogue, from the engine's allreduce_gradients), i.e. after
    backward() of the optimizer has returned."""
    size = dict(model_parameters())
    mine = partition_slices(world)[rank]
    cur, elems = [], 0
    for name in backward_order(norm_weight_first):
        if elems + size[name] > bucket_size:
            cur, elems = [], 0
        cur.append(name)
        elems += size[name]
    return any(n in mine for n in cur)


def prefetch_list(bucket_size, rank, world):
    """backward() starts the host-to-device copies of the last parameters of this rank's partition (in reverse
    model order) while their sizes fit into one bucket: params_in_partition holds whole parameters, also those
    that only partly belong to the rank, and numel() is the whole size."""
    size = dict(model_parameters())
    mine = partition_slices(world)[rank]
    out, budget = [], bucket_size
    for name in reversed([n for n, _ in model_parameters() if n in mine]):
        if size[name] > budget:
            break
        budget -= size[name]
        out.append(name)
    return out


def config():
    lines = open(os.path.join(APP, "logs", "run_b.log")).read().splitlines()
    c = lines[0]
    return {"bucket": int(re.search(r"reduce_bucket_size=(\d+)", c).group(1)),
            "world": int(re.search(r"world_size=(\d+)", c).group(1)),
            "accum": int(re.search(r"gradient_accumulation_steps=(\d+)", c).group(1)),
            "clip": float(re.search(r"gradient_clipping=([0-9.]+)", c).group(1)),
            "grad_norm": [float(re.search(r"grad_norm ([0-9.]+)", x).group(1)) for x in lines
                          if re.match(r"step \d+ ", x)],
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


def accumulations(recs, order, cfg, prefetch):
    """-> list of micro-batches with an accumulation: (global micro-batch index, [(param, copy op, add op, copy op
    that reads the sum last, norm read or None), ...] in handling order), the copy stream, the prefetched
    parameters of each of those micro-batches."""
    ops = [r for r in recs if r["type"] == "op"]
    h2d_streams = collections.Counter(r["stream"] for r in ops if r["kernels"] and r["kernels"][0].startswith("Memcpy HtoD"))
    only_h2d = [s for s in h2d_streams if all(r["kernels"] and r["kernels"][0].startswith("Memcpy HtoD")
                                              for r in ops if r["stream"] == s)]
    assert len(only_h2d) == 1, only_h2d
    copy_stream = only_h2d[0]
    accum, steps = cfg["accum"], cfg["steps"]
    # every backward() starts with the copy stream waiting for the compute stream: the micro-batch boundaries
    starts = [r["seq"] for r in recs if r["type"] == "event_wait" and r["stream"] == copy_stream]
    assert len(starts) == steps * accum, len(starts)
    copies, adds = collections.defaultdict(list), collections.defaultdict(list)
    for r in ops:
        m = bisect.bisect_right(starts, r["seq"]) - 1
        if r["stream"] == copy_stream:
            copies[m].append(r)
        elif r["name"] == "aten::add_":
            adds[m].append(r)
    assert len({r["stream"] for a in adds.values() for r in a}) == 1
    micro_with_add = list(range(accum)) + [s * accum + m for s in range(1, steps) for m in range(1, accum)]
    assert sorted(adds) == micro_with_add == sorted(copies), (sorted(adds), sorted(copies))
    n = len(order)
    size = dict(model_parameters())
    out, pre_of = [], {}
    for m in micro_with_add:
        # the very first micro-batch: the host sums do not exist yet (created by the first accumulation), so the
        # prefetch loop stops at once
        pre = prefetch if m > 0 else []
        C, A = copies[m], adds[m]
        assert len(C) == len(A) == n, (m, len(C), len(A), n)
        copy_of = dict(zip(pre + [p for p in order if p not in pre], C))
        assert all(copy_of[p]["seq"] < A[0]["seq"] for p in pre), m
        group = []
        for p, a in zip(order, A):
            c = copy_of[p]
            if p not in pre:  # copied right before its add
                nxt = next(r for r in ops if r["seq"] > c["seq"] and r["stream"] != copy_stream)
                assert nxt is a, (m, p, nxt["seq"], a["seq"])
            # what reads the staging buffer last: the next copy to the host on the same stream
            # (copy_gradients_to_cpu, or at the last micro-batch the optimizer's copy; .item() reads are
            # aten::_local_scalar_dense)
            fin = next(r for r in ops if r["seq"] > a["seq"] and r["stream"] == a["stream"]
                       and r["name"] == "aten::copy_" and r["kernels"] and r["kernels"][0].startswith("Memcpy DtoH"))
            # at the last micro-batch, the norm of the rank's part (for clipping) is taken in between: .double()
            # reads the staging buffer (set_norm_for_param_grad_in_gpu)
            nrm = next((r for r in ops if a["seq"] < r["seq"] < fin["seq"] and r["stream"] == a["stream"]
                        and r["name"] == "aten::_to_copy"), None)
            assert nrm is None or m % accum == accum - 1, m
            # big tensors take tens of microseconds to copy, small ones about one
            assert (c["t_end_us"] - c["t_start_us"] > 15) == (size[p] > 10000), (p, c)
            group.append((p, c, a, fin, nrm))
        out.append((m, group))
        pre_of[m] = pre
    return out, copy_stream, pre_of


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


def memory_events(plan, release="bucket", loop_variable=True, view="step_end"):
    """The order in which staging buffers are allocated and released, from the source.
    plan: per micro-batch with an accumulation (micro, last, buckets, prefetched, last bucket after backward).
      * backward() allocates the prefetched buffers first (copy stream, before any gradient exists).
      * Every staging buffer of a bucket stays allocated until the bucket is done (grads_in_ipg_bucket holds the
        gradient tensors, whose .data are the staging buffers); a prefetched one is taken out of the dict
        prefetched_staging when its parameter is handled, so it is released with its bucket as well - except the
        last one: backward()'s loop variable `staging` still refers to it, until backward() returns. The last
        bucket of the micro-batch is reduced after that (epilogue).
      * At the last micro-batch of a step the norm views (norm_for_param_grads) hold every buffer until step()
        ends (reset_cpu_buffers).
    The switches give simpler (wrong) readings: release "per_param" (when the gradient attribute is cleared) or
    "after_next"; loop_variable False; view "none" or "next_step".
    -> [("alloc" | "free", (micro, param))]"""
    ev, views = [], {}
    for m, last, bks, pre, epilogue in plan:
        keep_for_view = last and view != "none"
        for p in pre:
            ev.append(("alloc", (m, p)))
        held = pre[-1] if pre and loop_variable else None
        prev = None
        for bi, b in enumerate(bks):
            if held is not None and epilogue and bi == len(bks) - 1:
                # backward() has returned; a parameter of this very bucket is still in prefetched_staging and is
                # released with the bucket
                if held not in b and not keep_for_view:
                    ev.append(("free", (m, held)))
                held = None
            for p in b:
                if keep_for_view and view == "next_step" and p in views:
                    ev.append(("free", views.pop(p)))
                if p not in pre:
                    ev.append(("alloc", (m, p)))
                if keep_for_view:
                    views[p] = (m, p)
                    continue
                if release == "per_param" and p != held:
                    ev.append(("free", (m, p)))
                elif release == "after_next":
                    if prev is not None and prev != held:
                        ev.append(("free", (m, prev)))
                    prev = p
            if release == "bucket" and not keep_for_view:
                ev += [("free", (m, p)) for p in b if p != held]
        if prev is not None and prev != held:
            ev.append(("free", (m, prev)))
        if held is not None and not keep_for_view:
            ev.append(("free", (m, held)))
        if keep_for_view and view == "step_end":
            ev += [("free", k) for k in views.values()]
            views = {}
    return ev


def staging_memory(events, seg_order=None):
    """Runs the pool. -> ({(micro, param): (segment, offset, bytes)}, number of ties decided by an assumed segment
    order, number of segments)."""
    size = dict(model_parameters())
    pool = Pool((lambda si: si) if seg_order is None else (lambda si: seg_order.index(si)))
    where, out = {}, {}
    for kind, key in events:
        if kind == "alloc":
            nb = 4 * size[key[1]]
            w = pool.alloc(nb)
            where[key] = w
            out[key] = (w[0], w[1], nb)
        else:
            pool.free(where.pop(key))
    return out, pool.ties, len(pool.segs)


MEMORY_RULES = {}  # switches of memory_events() (the task authors try simpler readings with them)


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


def runs_set(runs, a, b, f):
    out = []
    for x0, x1, lab in runs:
        if x1 <= a or x0 >= b:
            out.append([x0, x1, lab])
            continue
        if x0 < a:
            out.append([x0, a, lab])
        out.append([max(x0, a), min(x1, b), f(lab)])
        if x1 > b:
            out.append([b, x1, lab])
    return out


def simulate(group, mem, snap, gap_us, copy_stream, last_micro, owned):
    """Every operation on staging memory of one micro-batch, in the order the GPU ran them. Content of an element:
    ((q, element of q's buffer), (p', element of p''s buffer), ...): q's host sum plus the gradients p' added there.
    -> {param: [[first, end, label], ...] over its elements}: what its last reader (the copy to the host) read, with
    label "unknown", "never", or (q, shift, ((p', shift'), ...)): element i held A(q)[i + shift] + G(p')[i + shift']."""
    events = []
    for j, (p, c, a, f, nrm) in enumerate(group):
        seg, off, nb = mem[j]
        lo, hi = off // 4, (off + nb) // 4
        if last_micro:  # the optimizer's copy (and the norm) read the rank's part only
            first, count = owned[p]
            flo, fhi = lo + first, lo + first + count
        else:
            flo, fhi = lo, hi
        events += [("h2d", j, c, seg, lo, hi), ("add", j, a, seg, lo, hi), ("fin", j, f, seg, flo, fhi)]
        if nrm is not None:
            events.append(("nrm", j, nrm, seg, flo, fhi))
    races = collections.defaultdict(list)
    for x in events:
        for y in events:
            if x[2]["seq"] >= y[2]["seq"] or x[2]["stream"] == y[2]["stream"] or x[3] != y[3]:
                continue
            if "h2d" not in (x[0], y[0]):
                continue  # only the copies write on the copy stream; everything else is on the reduction stream
            lo, hi = max(x[4], y[4]), min(x[5], y[5])
            if lo >= hi:
                continue
            if snap[y[2]["seq"]].get(x[2]["stream"], -1) >= x[2]["seq"] or \
                    snap[x[2]["seq"]].get(y[2]["stream"], -1) >= y[2]["seq"]:
                continue
            ox, oy = x[2], y[2]
            if ox["t_end_us"] + gap_us <= oy["t_start_us"] or oy["t_end_us"] + gap_us <= ox["t_start_us"]:
                continue
            races[id(x)].append((lo, hi))
            races[id(y)].append((lo, hi))
    content = collections.defaultdict(lambda: [[0, 1 << 40, "never"]])
    out, norm_out = {}, {}
    for ev in sorted(events, key=lambda e: (e[2]["t_start_us"], e[2]["seq"])):
        kind, j, op, seg, lo, hi = ev
        p = group[j][0]
        plo = mem[j][1] // 4
        if kind == "h2d":
            content[seg] = runs_set(content[seg], lo, hi, lambda _, p=p, lo=lo: ((p, lo), ()))
        else:
            if kind in ("fin", "nrm"):
                rd = []
                for x0, x1, lab in content[seg]:
                    if x1 <= lo or x0 >= hi:
                        continue
                    if lab not in ("unknown", "never"):
                        (q, qlo), adds = lab
                        lab = (q, plo - qlo, tuple(sorted((pp, plo - pl) for pp, pl in adds)))
                    rd.append([max(x0, lo) - plo, min(x1, hi) - plo, lab])
                for r0, r1 in races.get(id(ev), ()):
                    rd = runs_set(rd, r0 - plo, r1 - plo, lambda _: "unknown")
                (out if kind == "fin" else norm_out)[p] = rd
            else:
                content[seg] = runs_set(content[seg], lo, hi, lambda lab, t=(p, plo): lab if lab in (
                    "unknown", "never") else (lab[0], lab[1] + (t,)))
        if kind in ("h2d", "add"):
            for r0, r1 in races.get(id(ev), ()):
                content[seg] = runs_set(content[seg], r0, r1, lambda _: "unknown")
    return out, norm_out


def solve_rank(rank, cfg, gap_us, norm_weight_first, seg_order=None):
    world, accum, steps = cfg["world"], cfg["accum"], cfg["steps"]
    size = dict(model_parameters())
    parts = partition_slices(world)
    recs = load(rank)
    bks = buckets(cfg["bucket"], rank, world, norm_weight_first)
    order = [p for b in bks for p in b]
    acc, copy_stream, pre_of = accumulations(recs, order, cfg, prefetch_list(cfg["bucket"], rank, world))
    epilogue = last_bucket_after_backward(cfg["bucket"], rank, world, norm_weight_first)
    plan = [(m, m % accum == accum - 1, bks, pre_of[m], epilogue) for m, _ in acc]
    where, ties, n_segs = staging_memory(memory_events(plan, **MEMORY_RULES), seg_order)
    snap = happens_before(recs)
    owned = {p: (a, a + k) for p, (a, k) in parts[rank].items()}
    state = {p: [(0, size[p], ZERO)] for p in owned}
    kept, handed, norms = {}, {}, {}

    def judge(p, reads):
        runs = []
        for lo, hi, lab in reads:
            if lab == "unknown":
                part = [(lo, hi, UNK)]
            elif lab == "never" or lab[2] != ((p, 0),):
                part = [(lo, hi, BAD)]  # another gradient added, or p's own missing (overwritten after the add)
            else:
                q, shift, _ = lab
                mine = rl_slice(state[p], lo, hi)
                if q == p and shift == 0:
                    part = [(x, y, BAD if v == BAD else UNK if v == UNK else OK) for x, y, v in mine]
                else:  # another parameter's host sum: harmless only if both were still zeros
                    other = rl_slice(state[q], lo + shift, hi + shift)
                    part = rl_combine(mine, other, lambda u, w: OK if (u == ZERO and w == ZERO) else BAD)
                part = [(x + lo, y + lo, v) for x, y, v in part]
            runs += part
        return fill_unknown(runs, size[p])

    def label(runs, a, b):
        vs = {v for _, _, v in rl_slice(runs, a, b)}
        return "wrong" if BAD in vs else "unknown" if UNK in vs else "correct"
    by_micro, mem_of = {}, {}
    for m, group in acc:
        by_micro[m] = group
        mem_of[m] = [where[(m, x[0])] for x in group]
    for m in range(steps * accum):
        step, micro = divmod(m, accum)
        group = by_micro.get(m)
        reads, norm_reads = simulate(group, mem_of[m], snap, gap_us, copy_stream, micro == accum - 1,
                                     parts[rank]) if group is not None else (None, None)
        new = {}
        for p in owned:
            if group is None:
                new[p] = [(0, size[p], OK)]  # nothing added: the gradient of this micro-batch only
                continue
            new[p] = judge(p, reads[p])
        if micro < accum - 1:
            for p, (a, b) in owned.items():
                kept[(rank, step, micro, p)] = label(new[p], a, b)
            state = new
        else:
            for p, (a, b) in owned.items():
                handed[(rank, step, p)] = label(new[p], a, b)
                if norm_reads and p in norm_reads:
                    norms[(rank, step, p)] = label(judge(p, norm_reads[p]), a, b)
                else:  # the norm is taken in step() from the kept view: what the copy to the optimizer read
                    norms[(rank, step, p)] = handed[(rank, step, p)]
    return kept, handed, norms, ties, n_segs


def fill_unknown(runs, n):
    """runs over parts of [0, n) -> runs over all of it, the rest UNK."""
    out, cur = [], 0
    for x, y, v in sorted(runs):
        if x > cur:
            out.append((cur, x, UNK))
        out.append((x, y, v))
        cur = y
    if cur < n:
        out.append((cur, n, UNK))
    return out


def solve(gap_us=GAP_US, norm_weight_first=True):
    """Every rank; where the staging memory depends on the unknown order of segment addresses (a tie between
    equal-sized free blocks in two segments), every order is tried and entries that differ become unknown."""
    import itertools
    cfg = config()
    world, accum, steps = cfg["world"], cfg["accum"], cfg["steps"]
    names = [n for n, _ in model_parameters()]
    kept, handed, norms = {}, {}, {}
    for rank in range(world):
        k, h, n, ties, n_segs = solve_rank(rank, cfg, gap_us, norm_weight_first)
        if ties:
            for perm in itertools.permutations(range(n_segs)):
                k2, h2, n2, _, _ = solve_rank(rank, cfg, gap_us, norm_weight_first, list(perm))
                k = {x: (v if k2[x] == v else "unknown") for x, v in k.items()}
                h = {x: (v if h2[x] == v else "unknown") for x, v in h.items()}
                n = {x: (v if n2[x] == v else "unknown") for x, v in n.items()}
        kept.update(k)
        handed.update(h)
        norms.update(n)
    # Gradient clipping (gradient_clipping in the configuration; step() -> unscale_and_clip_grads): every gradient
    # of the step is divided by (global norm + 1e-6) / clip when that is above 1. The global norm is made of the
    # norms of every rank's part of every tensor, each taken from the staging buffer at the last micro-batch. If
    # one of them read something wrong and the run clipped (the log's grad_norm is its global norm), the factor is
    # wrong for every tensor; if the run did not clip, whether it should have is not known.
    applied = {}
    for step in range(steps):
        nv = [v for (r, st, p), v in norms.items() if st == step]
        clipped = cfg["clip"] > 0 and (cfg["grad_norm"][step] + 1e-6) / cfg["clip"] > 1
        factor = ("wrong" if clipped else "unknown") if "wrong" in nv else "unknown" if "unknown" in nv else "correct"
        for p in names:
            vs = [handed[(r, step, p)] for r in range(world) if (r, step, p) in handed] + [factor]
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
        "explanation": "Each parameter's kept sum is copied to the GPU into a staging buffer allocated on a stream "
                       "of its own; the add and the copy back to the host run later on the reduction stream, but "
                       "nothing tells the memory pool, so once the bucket's list lets the buffer go, a later "
                       "parameter's copy can overwrite it first. Buffers prefetched in backward() go with their "
                       "bucket too, except the last one, which backward()'s loop variable holds until it returns. "
                       "At the last micro-batch the norm views hold the "
                       "buffers until step(); a wrong sum anywhere makes the clipping factor wrong for all tensors.",
    }
    json.dump(ans, open(os.path.join(APP, "answer.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
