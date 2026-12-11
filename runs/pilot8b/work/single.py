import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/work')
from model import CHUNKS, spans
from timing import R, flush_ops, push_ops

# For single-span chunks: is the in-place all_reduce finished before the next buffer is allocated?
for s in range(2, 8):
    for c in range(1, 9):
        multi = len(spans(CHUNKS[c - 1])) > 1
        row = []
        for r in range(4):
            fl, pu = R[r][s]
            f = fl[c - 1]
            ar = f['ar']
            # last host time of the flush
            last = max([y.get('t_us', y.get('t_submit_us', 0)) for y in f['evs']] +
                       [o['t_submit_us'] for o in f['ops20']])
            nxt = push_ops(r, s, c + 1)[0]
            sub = nxt[2]
            if ar['t_end_us'] < last:
                st = 'FREE'
            elif ar['t_end_us'] > sub:
                st = 'busy'
            else:
                st = 'AMBIG'
            row.append(f'r{r}:{st}(ARend={ar["t_end_us"]:.0f} last={last:.0f} sub={sub:.0f})')
        print(f's{s} c{c} {"multi " if multi else "single"} ' + ' | '.join(row))
