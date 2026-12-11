import json

BASE = '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/app/trace/'

# ---------------- parameter layout -----------------
def params():
    P = [('pos', 32 * 256), ('out_bias', 4096), ('tok.weight', 4096 * 256)]
    D = 256
    for b in range(6):
        pre = f'blocks.{b}.'
        P += [(pre + 'ln1.weight', D), (pre + 'ln1.bias', D),
              (pre + 'attn.in_proj_weight', 3 * D * D), (pre + 'attn.in_proj_bias', 3 * D),
              (pre + 'attn.out_proj.weight', D * D), (pre + 'attn.out_proj.bias', D),
              (pre + 'ln2.weight', D), (pre + 'ln2.bias', D),
              (pre + 'fc1.weight', 4 * D * D), (pre + 'fc1.bias', 4 * D),
              (pre + 'fc2.weight', 4 * D * D), (pre + 'fc2.bias', D)]
    P += [('ln_f.weight', D), ('ln_f.bias', D)]
    return P

PARAMS = params()
SIZE = dict(PARAMS)
OFF = {}
o = 0
for n, s in PARAMS:
    OFF[n] = o
    o += s
TOTAL = o
assert TOTAL == 5799936
PART = TOTAL // 4


def owners(name):
    """list of (rank, start_in_param, end_in_param)"""
    a, b = OFF[name], OFF[name] + SIZE[name]
    res = []
    for r in range(4):
        lo, hi = max(a, r * PART), min(b, (r + 1) * PART)
        if lo < hi:
            res.append((r, lo - a, hi - a))
    return res


def grad_order():
    D = []
    D += ['out_bias', 'ln_f.weight', 'ln_f.bias']
    for b in range(5, -1, -1):
        pre = f'blocks.{b}.'
        D += [pre + 'fc2.bias', pre + 'fc2.weight', pre + 'fc1.bias', pre + 'fc1.weight',
              pre + 'ln2.weight', pre + 'ln2.bias', pre + 'attn.out_proj.bias', pre + 'attn.out_proj.weight',
              pre + 'attn.in_proj_bias', pre + 'attn.in_proj_weight', pre + 'ln1.weight', pre + 'ln1.bias']
    D += ['pos', 'tok.weight']
    return D


CHUNK = 600000


def chunks():
    res = []
    cur = []
    n = 0
    for p in grad_order():
        s = SIZE[p]
        if n + s > CHUNK:
            res.append(cur)
            cur = []
            n = 0
        cur.append(p)
        n += s
    res.append(cur)
    return res


CHUNKS = chunks()


def layout(ch):
    """offsets in buffer"""
    L = {}
    o = 0
    for p in ch:
        L[p] = (o, o + SIZE[p])
        o += SIZE[p]
    return L, o


def spans(ch):
    """dest spans as in sync_flat_grads: list of (rank, start, end) in buffer"""
    out = []
    cur = 0
    for p in ch:
        own = owners(p)
        own.sort(key=lambda t: t[1])
        for (r, lo, hi) in own:
            n = hi - lo
            if out and out[-1][0] == r:
                out[-1] = (r, out[-1][1], out[-1][2] + n)
            else:
                out.append((r, cur, cur + n))
            cur += n
    return out


if __name__ == '__main__':
    for i, ch in enumerate(CHUNKS):
        L, n = layout(ch)
        print(f'chunk {i+1}: numel {n}')
        for p in ch:
            print(f'    {p:32s} [{L[p][0]:7d},{L[p][1]:7d})  owners {owners(p)}')
        print('    spans', spans(ch))
