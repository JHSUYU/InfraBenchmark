# Layout of the flat buffer, buckets and dest spans, following flat_optimizer.py
W = 4
CHUNK = 262144

def model_params():
    ps = [("pos", 32*256), ("out_bias", 4096), ("tok.weight", 4096*256)]
    for b in range(6):
        p = f"blocks.{b}."
        ps += [(p+"ln1.weight",256),(p+"ln1.bias",256),(p+"attn.in_proj_weight",768*256),(p+"attn.in_proj_bias",768),
               (p+"attn.out_proj.weight",256*256),(p+"attn.out_proj.bias",256),(p+"ln2.weight",256),(p+"ln2.bias",256),
               (p+"fc1.weight",1024*256),(p+"fc1.bias",1024),(p+"fc2.weight",256*1024),(p+"fc2.bias",256)]
    ps += [("ln_f.weight",256),("ln_f.bias",256)]
    return ps

PARAMS = model_params()
NUMEL = dict(PARAMS)
FLAT = {}
off = 0
for n, k in PARAMS:
    FLAT[n] = off; off += k
TOTAL = off
assert TOTAL == 5799936 and TOTAL % (2*W) == 0
PSIZE = TOTAL // W

def owners(n):
    """list of (rank, owner_offset_in_param, numel_in_rank)"""
    s, e = FLAT[n], FLAT[n] + NUMEL[n]
    res = []
    for r in range(W):
        a, b = r*PSIZE, (r+1)*PSIZE
        lo, hi = max(s, a), min(e, b)
        if lo < hi:
            res.append((r, lo - s, hi - lo))
    return res

def push_order(op_order=("attn.out_proj.bias", "attn.out_proj.weight"), ln_order=("weight","bias")):
    o = ["out_bias", "ln_f."+ln_order[0], "ln_f."+ln_order[1]]
    for b in range(5, -1, -1):
        p = f"blocks.{b}."
        o += [p+"fc2.bias", p+"fc2.weight", p+"fc1.bias", p+"fc1.weight", p+"ln2."+ln_order[0], p+"ln2."+ln_order[1],
              p+op_order[0], p+op_order[1], p+"attn.in_proj_bias", p+"attn.in_proj_weight", p+"ln1."+ln_order[0], p+"ln1."+ln_order[1]]
    o += ["pos", "tok.weight"]
    assert len(o) == 77 and set(o) == set(NUMEL)
    return o

def buckets(order):
    """returns list of buckets: dict(params=[(name, slot_offset)], numel, oversize, spans=[(dst, off, numel)])"""
    res = []
    cur = []; cur_n = 0; overs = False
    def close():
        nonlocal cur, cur_n, overs
        # spans
        spans = []; prev = -1; curr = 0
        for name, _ in cur:
            ow = sorted(owners(name), key=lambda t: t[1])
            for idx, (pid, o, _) in enumerate(ow):
                numel = NUMEL[name] - o if idx == len(ow) - 1 else ow[idx+1][1] - o
                if pid == prev:
                    a, b, c = spans[-1]; spans[-1] = (a, b, c + numel)
                else:
                    spans.append((pid, curr, numel))
                curr += numel; prev = pid
        res.append(dict(params=list(cur), numel=cur_n, oversize=overs, spans=spans))
        cur = []; cur_n = 0; overs = False
    for name in order:
        k = NUMEL[name]
        if cur_n + k > CHUNK:
            close()
        if k > CHUNK:
            overs = True
            cur.append((name, None))
        else:
            cur.append((name, cur_n))
        cur_n += k
    close()
    return res

def owned_by(name, r):
    return any(x[0] == r for x in owners(name))

if __name__ == "__main__":
    for n,_ in PARAMS:
        if len(owners(n))>1: print("split", n, owners(n))
    B = buckets(push_order())
    print(len(B), "buckets")
    for j, b in enumerate(B):
        sig = []
        for r in range(W):
            ncb = sum(1 for s in b['spans'] if s[0]==r) if len(b['spans'])>1 else 0
            nk = sum(1 for n,_ in b['params'] if owned_by(n, r))
            sig.append((ncb, nk))
        print(j, j%2, b['numel'], 'cat' if len(b['spans'])>1 else '   ', [n for n,_ in b['params']], b['spans'], sig)
