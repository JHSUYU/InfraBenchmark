# Model of ZeRO-1 bucketing (stage_1_and_2.py) for this run, and comparison to trace token sequences.
import json, sys
HIDDEN = (128, 640, 256, 896, 192, 448)
in_dim, dim, out_dim = 160, 320, 48
params = [("in_proj.weight", dim*in_dim), ("in_proj.bias", dim)]
for k, h in enumerate(HIDDEN):
    params += [(f"blocks.{k}.gamma", dim), (f"blocks.{k}.fc1.weight", h*dim), (f"blocks.{k}.fc1.bias", h),
               (f"blocks.{k}.fc2.weight", dim*h), (f"blocks.{k}.fc2.bias", dim)]
params += [("head.weight", out_dim*dim), ("head.bias", out_dim)]
numel = dict(params)
WS = 4; BUCKET = 150000
total = sum(numel.values()); psize = total / WS
flat_off = {}
o = 0
for n, c in params:
    flat_off[n] = o; o += c

def partitions_of(name):
    s = flat_off[name]; e = s + numel[name]
    res = []
    for p in range(WS):
        ps, pe = p*psize, (p+1)*psize
        if ps <= s < pe:
            res.append((p, 0))
        elif s < ps < e:
            res.append((p, int(ps - s)))
    return res  # (partition, grad_start_offset)

def in_partition(name, r):
    return any(p == r for p, _ in partitions_of(name))

# backward hook order (bias before weight; gamma first in each block)
order = ["head.bias", "head.weight"]
for k in reversed(range(6)):
    order += [f"blocks.{k}.gamma", f"blocks.{k}.fc2.bias", f"blocks.{k}.fc2.weight",
              f"blocks.{k}.fc1.bias", f"blocks.{k}.fc1.weight"]
order += ["in_proj.bias", "in_proj.weight"]
assert sorted(order) == sorted(numel)

def simulate(rank):
    """returns list of tokens, and bucket descriptions"""
    toks = []
    buckets = []
    ipg_index = 0
    cur = []  # params in bucket
    elems = 0
    xl = None
    gip_allocated = False
    def reduce(final=False):
        nonlocal cur, elems, xl, gip_allocated
        b = {"params": list(cur), "xl": xl is not None, "buf": None if xl is not None else ipg_index, "trigger_tok": len(toks)}
        # offsets inside buffer
        offs = {}
        oo = 0
        for p in cur:
            offs[p] = oo; oo += numel[p]
        b["offs"] = offs; b["size"] = oo
        toks.append("T")
        toks.append("div")
        # rank_and_offsets
        rao = []
        curr = 0; prev = -1
        for p in cur:
            pids = sorted(partitions_of(p), key=lambda t: t[1])
            for idx, (pid, off) in enumerate(pids):
                n = numel[p] - off if idx == len(pids)-1 else pids[idx+1][1] - off
                if pid == prev:
                    a, bo, nn = rao[-1]; rao[-1] = (a, bo, nn + n)
                else:
                    rao.append((pid, curr, n))
                curr += n; prev = pid
        b["slices"] = rao
        # allreduce_and_scatter
        small = []; nsum = 0; calls = []
        for (dst, bo, n) in rao:
            small.append((dst, bo, n)); nsum += n
            if nsum > BUCKET:
                calls.append(small); small = []; nsum = 0
        if small: calls.append(small)
        b["calls"] = calls
        for c in calls:
            if len(c) > 1: toks.append("cat")
            toks.append("AR")
            for (dst, bo, n) in c:
                if dst == rank and len(c) > 1:
                    toks.append("cp20")
        for p in cur:
            if in_partition(p, rank):
                if not gip_allocated:
                    toks.append("empty20"); gip_allocated = True
                toks.append("cp20")
        buckets.append(b)
        cur = []; elems = 0; xl = None
    for p in order:
        if elems + numel[p] > BUCKET:
            reduce()
            ipg_index = 1 - ipg_index
        if numel[p] > BUCKET:
            xl = p
        else:
            toks.append("C7")
        cur.append(p); elems += numel[p]
    reduce(final=True)
    return toks, buckets

def trace_tokens(rank, step):
    base = '/tmp/claude-15537507/s/242905464494/scratchpad/pilot3/app/trace/'
    recs = [json.loads(l) for l in open(f'{base}rank{rank}.jsonl')]
    cur = None; out = []; started = False; empties = 0
    sel = []
    for r in recs:
        if r['type'] == 'step_begin': cur = r['step']
        if cur != step: continue
        sel.append(r)
    # find backward start: first aten::mse_loss_backward
    i0 = next(i for i, r in enumerate(sel) if r['type'] == 'op' and r['name'] == 'aten::mse_loss_backward')
    # end: first sync_device after i0
    i1 = next(i for i in range(i0, len(sel)) if sel[i]['type'] == 'sync_device')
    s7 = None
    for r in sel[i0:i1]:
        t = r['type']
        if t == 'op':
            if r['name'] == 'aten::copy_' and r['stream'] == 7: out.append(("C7", r))
            elif r['stream'] == 7: pass
            elif r['name'].startswith('nccl::'): out.append(("AR", r))
            elif r['name'] == 'aten::div_': out.append(("div", r))
            elif r['name'] == 'aten::cat': out.append(("cat", r))
            elif r['name'] == 'aten::copy_': out.append(("cp20", r))
            elif r['name'] == 'aten::empty': out.append(("empty20", r))
            else: out.append(("?"+r['name'], r))
        elif t == 'event_record' and r['stream'] == 7:
            out.append(("T", r))
    return out, sel[i0:i1+1]

if __name__ == "__main__":
    for rank in range(4):
        mt, _ = simulate(rank)
        for step in range(1, 8):
            tt, _ = trace_tokens(rank, step)
            tn = [x for x, _ in tt]
            ok = tn == mt
            print(rank, step, "MATCH" if ok else "MISMATCH", len(mt), len(tn))
            if not ok:
                for i, (a, b) in enumerate(zip(mt, tn)):
                    if a != b:
                        print("  first diff at", i, mt[max(0,i-3):i+5], tn[max(0,i-3):i+5]); break
