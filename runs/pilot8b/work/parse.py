import json, sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/work')
from model import CHUNKS, layout, spans, owners, SIZE

BASE = '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/app/trace/'


def load(r):
    return [json.loads(l) for l in open(BASE + f'rank{r}.jsonl')]


def parse(r):
    """returns dict step -> list of flush dicts (index 0..9 for chunk 1..10), plus push copies per chunk"""
    recs = load(r)
    n = len(recs)
    # find forward starts
    fwd = [i for i, x in enumerate(recs) if x['type'] == 'op' and x['name'] == 'aten::embedding']
    ag = [i for i, x in enumerate(recs) if x['type'] == 'op' and x['name'] == 'nccl::all_gather_into_tensor']
    # steps: step s forward at fwd[k]; first fwd is step 8-len(fwd)
    nsteps = len(fwd)
    first_step = 8 - nsteps
    steps = {}
    for k, fi in enumerate(fwd):
        s = first_step + k
        end = ag[ag.index(next(a for a in ag if a > fi))]
        steps[s] = (fi, end)
    out = {}
    for s, (fi, end) in steps.items():
        flushes = []
        pushes = {1: []}
        cur_chunk = 1
        i = fi
        while i < end:
            x = recs[i]
            if (x['type'] == 'event_record' and x['stream'] == 7 and recs[i + 1]['type'] == 'event_wait'
                    and recs[i + 1]['stream'] == 20):
                f = {'start_seq': x['seq'], 't_host': x['t_us'], 'ops20': [], 'ar': None, 'evs': []}
                j = i + 1
                while j < end:
                    y = recs[j]
                    if y['type'] == 'op' and y['stream'] == 20:
                        f['ops20'].append(y)
                    elif y['type'] == 'op' and y['stream'] == 16 and y['name'] == 'nccl::all_reduce':
                        if f['ar'] is None:
                            f['ar'] = y
                        else:
                            break
                    elif y['type'] == 'op' and y['stream'] == 7:
                        break
                    elif y['type'] == 'event_record' and y['stream'] == 7:
                        break
                    elif y['type'] in ('sync_device',):
                        break
                    f['evs'].append(y)
                    j += 1
                flushes.append(f)
                cur_chunk += 1
                pushes[cur_chunk] = []
                i = j
                continue
            if x['type'] == 'op' and x['stream'] == 7 and x['name'] == 'aten::copy_' and cur_chunk <= 9:
                pushes[cur_chunk].append(x)
            i += 1
        out[s] = (flushes, pushes)
    return out


if __name__ == '__main__':
    for r in range(4):
        P = parse(r)
        for s, (fl, pu) in sorted(P.items()):
            print('rank', r, 'step', s, 'nflush', len(fl), 'pushes', {k: len(v) for k, v in pu.items()})
            for c, f in enumerate(fl, 1):
                names = [o['name'].split('::')[1] for o in f['ops20']]
                print('   chunk', c, names.count('div_'), names.count('cat'), names.count('copy_'), 'AR' if f['ar'] else '-')
