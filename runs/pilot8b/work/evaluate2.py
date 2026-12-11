"""Evaluate entries under model M2 (allocator: lowest-address free block; single-destination buffers held
until their in-place all_reduce ends). Hazard only when the buffer of chunk c+1 is the same block as chunk c."""
import sys, json
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/work')
import evaluate as E
from model import owners
from slots import simulate

if len(sys.argv) > 1 and sys.argv[1] == 'touch_ordered':
    E.TOUCH_UNKNOWN = False

SIM = {(r, s): simulate(r, s) for r in range(4) for s in range(2, 8)}


def alias_sets(r, s):
    """list of dict c -> bool (B(c+1) same block as Bc) for every possible allocation history"""
    out = []
    for a in SIM[(r, s)]:
        out.append({c: (a[c] == a[c - 1]) for c in range(1, 9)})  # a[c] is slot of B(c+1)
    return out


def combine(vals, unk='unknown'):
    vals = set(vals)
    if len(vals) == 1:
        return vals.pop()
    return unk


def handed_m2(r, s, T):
    c = E.chunk_of(T)
    sts = []
    whys = []
    for al in alias_sets(r, s):
        ap = al.get(c - 1, False) if c > 1 else False
        an = al.get(c, False) if c < 9 else False
        st, why = E.handed(r, s, c, T, ap, an)
        sts.append(st)
        whys.append((ap, an, why))
    return combine(sts), whys


def applied_m2(s, T):
    c = E.chunk_of(T)
    hs = {r: handed_m2(r, s, T)[0] for r in range(4)}
    if 'corrupted' in hs.values():
        app = 'wrong'
    elif 'unknown' in hs.values():
        app = 'unknown'
    else:
        app = 'correct'
    for o in [o for (o, a, b) in owners(T)]:
        sts = []
        for al in alias_sets(o, s):
            an = al.get(c, False) if c < 9 else False
            st, why = E.owner_path(o, s, c, T, an)
            sts.append(st)
        st = combine(sts)
        if st == 'wrong':
            app = 'wrong'
        elif st == 'unknown' and app == 'correct':
            app = 'unknown'
    return app, hs


if __name__ == '__main__':
    Q = json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/app/questions.json'))
    print('=== handed_over')
    for q in Q['handed_over']:
        if q['step'] < 2:
            print(q, '-> not_recorded')
            continue
        st, whys = handed_m2(q['rank'], q['step'], q['tensor'])
        print(q, '->', st)
        seen = set()
        for ap, an, why in whys:
            key = (ap, an, tuple(why))
            if key in seen:
                continue
            seen.add(key)
            print(f'      alias_prev={ap} alias_next={an}', why)
    print('=== applied')
    for q in Q['applied']:
        if q['step'] < 2:
            print(q, '-> not_recorded')
            continue
        app, hs = applied_m2(q['step'], q['tensor'])
        print(q, '->', app, hs)
