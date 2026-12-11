import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/work')
from model import CHUNKS, layout, spans, owners, SIZE
from parse import parse

R = {r: parse(r) for r in range(4)}


def flush_ops(r, s, c):
    """ops of flush c (1-based) on Bc with regions; returns list of (label, stream, st, en, kind, (lo,hi))"""
    fl, pu = R[r][s]
    f = fl[c - 1]
    ch = CHUNKS[c - 1]
    L, n = layout(ch)
    sp = spans(ch)
    multi = len(sp) > 1
    ops = []
    o20 = list(f['ops20'])
    div = o20.pop(0)
    assert div['name'] == 'aten::div_'
    ops.append(('div', 20, div['t_submit_us'], div['t_start_us'], div['t_end_us'], 'RW', (0, n)))
    if multi:
        cat = o20.pop(0)
        assert cat['name'] == 'aten::cat', cat
        ops.append(('cat', 20, cat['t_submit_us'], cat['t_start_us'], cat['t_end_us'], 'R', (0, n)))
    ar = f['ar']
    if not multi:
        ops.append(('AR', 16, ar['t_submit_us'], ar['t_start_us'], ar['t_end_us'], 'RW', (0, n)))
    else:
        ops.append(('ARcat', 16, ar['t_submit_us'], ar['t_start_us'], ar['t_end_us'], '-', None))
    # copy backs
    if multi:
        for (dr, lo, hi) in sp:
            if dr == r:
                cp = o20.pop(0)
                assert cp['name'] == 'aten::copy_'
                ops.append((f'cb[{lo},{hi})', 20, cp['t_submit_us'], cp['t_start_us'], cp['t_end_us'], 'W', (lo, hi)))
    for p in ch:
        if any(o[0] == r for o in owners(p)):
            if c == 10:
                continue
            cp = o20.pop(0)
            assert cp['name'] == 'aten::copy_'
            ops.append((f'keep {p}', 20, cp['t_submit_us'], cp['t_start_us'], cp['t_end_us'], 'R', L[p]))
    assert not o20 or c == 10, (r, s, c, o20)
    return ops, f


def push_ops(r, s, c):
    fl, pu = R[r][s]
    ch = CHUNKS[c - 1]
    L, n = layout(ch)
    cps = pu[c]
    assert len(cps) == len(ch), (r, s, c, len(cps), len(ch))
    return [(f'push {p}', 7, x['t_submit_us'], x['t_start_us'], x['t_end_us'], 'W', L[p]) for p, x in zip(ch, cps)]


def ov(a, b):
    return a[0] < b[1] and b[0] < a[1]


def rel(x, y):
    # x, y: (st, en)
    if x[1] < y[0]:
        return '<'
    if y[1] < x[0]:
        return '>'
    if x[1] == y[0]:
        return '<='
    if y[1] == x[0]:
        return '>='
    return 'OVL'


if __name__ == '__main__':
    steps = [int(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else range(2, 8)
    chs = [int(a) for a in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(1, 9)
    for s in steps:
        for c in chs:
            for r in range(4):
                ops, f = flush_ops(r, s, c)
                nxt = push_ops(r, s, c + 1) if c + 1 <= 9 else []
                print(f'--- step {s} chunk {c} rank {r}  flush host t={f["t_host"]}')
                for o in ops:
                    print(f'     {o[0]:45s} s{o[1]} sub={o[2]:<10} [{o[3]}, {o[4]}] {o[5]} {o[6]}')
                for p in nxt:
                    rels = []
                    for o in ops:
                        if o[6] is not None and ov(o[6], p[6]):
                            rels.append(f'{o[0].split()[0]}{rel((p[3], p[4]), (o[3], o[4]))}')
                    print(f'   > {p[0]:43s} s7 sub={p[2]:<10} [{p[3]}, {p[4]}] {p[6]}  vs: {" ".join(rels)}')
