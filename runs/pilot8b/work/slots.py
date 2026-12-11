"""Model M2: caching allocator hands out the lowest-address free bucket-sized block.
Buffers of a single-destination flush (in-place NCCL all_reduce, recordStream on the NCCL stream)
stay unavailable until that all_reduce has finished; multi-destination buffers are free at once.
Enumerates every allocation outcome that the recording allows."""
import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/work')
from model import CHUNKS, spans
from timing import R, push_ops


def is_multi(c):
    return len(spans(CHUNKS[c - 1])) > 1


def window(r, s, c):
    fl, pu = R[r][s]
    f = fl[c - 1]
    last = max([y.get('t_us', y.get('t_submit_us', 0)) for y in f['evs']] + [o['t_submit_us'] for o in f['ops20']])
    sub = push_ops(r, s, c + 1)[0][2]
    return last, sub


def ar_end(r, s, c):
    return R[r][s][0][c - 1]['ar']['t_end_us']


def simulate(r, s):
    """returns list of (assignment tuple slot[c] for c=1..9)"""
    results = []

    def rec(c, slots, assign):
        # slots: list of ('used') or ('free') or ('pend', t)
        if c == 9:
            results.append(tuple(assign))
            return
        # free buffer of chunk c
        slots = list(slots)
        k = assign[c - 1]
        slots[k] = 'free' if is_multi(c) else ('pend', ar_end(r, s, c))
        last, sub = window(r, s, c)
        # possible states at allocation time
        definite_free = []
        ambiguous = []
        for i, st in enumerate(slots):
            if st == 'free':
                definite_free.append(i)
            elif isinstance(st, tuple):
                if st[1] < last:
                    definite_free.append(i)
                elif st[1] <= sub:
                    ambiguous.append(i)
        cands = []
        lowest_def = min(definite_free) if definite_free else len(slots)
        amb_low = sorted(a for a in ambiguous if a < lowest_def)
        # each ambiguous lower slot may or may not be free; choice = lowest free
        opts = set([lowest_def])
        for a in amb_low:
            opts.add(a)
        for choice in sorted(opts):
            ns = list(slots)
            # release everything definitely released (state bookkeeping) and ambiguous ones lower than choice are not free
            for i, st in enumerate(ns):
                if isinstance(st, tuple) and st[1] < last:
                    ns[i] = 'free'
            if choice == len(ns):
                ns.append('used')
            else:
                ns[choice] = 'used'
            rec(c + 1, ns, assign + [choice])

    rec(1, ['used'], [0])
    return results


if __name__ == '__main__':
    for s in range(2, 8):
        for r in range(4):
            res = simulate(r, s)
            print(f'step {s} rank {r}: ', '  '.join(''.join(str(x) for x in a) for a in res))
