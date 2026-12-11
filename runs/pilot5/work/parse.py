import json, sys
sys.path.insert(0, '.')
from layout import *

TR = '/tmp/claude-15537507/s/242905464494/scratchpad/pilot5/app/trace/rank{}.jsonl'

def load(r):
    return [json.loads(l) for l in open(TR.format(r))]

def parse_rank(r, order=None):
    """Returns dict step -> dict(pushes={name: op}, flushes=[...])"""
    recs = load(r)
    order = order or push_order()
    steps = {}
    # find step segments: by all_gather ops. segment i (0..6) => step i+1
    ag = [i for i, d in enumerate(recs) if d['type'] == 'op' and d['name'] == 'nccl::all_gather_into_tensor']
    assert len(ag) == 7
    bounds = [0] + [i + 1 for i in ag]
    for si in range(7):
        step = si + 1
        seg = recs[bounds[si]:bounds[si + 1]]
        # backward start: two aten::empty on s7
        emp = [k for k, d in enumerate(seg) if d['type'] == 'op' and d['name'] == 'aten::empty' and d['stream'] == 7]
        complete = len(emp) == 2
        start = emp[1] + 1 if complete else 0
        # end of backward: first sync_device after start
        end = next(k for k in range(start, len(seg)) if seg[k]['type'] == 'sync_device')
        steps[step] = dict(complete=complete, recs=seg[start:end], all=seg)
    out = {}
    for step, st in steps.items():
        R = st['recs']
        flushes = []
        pushes = []  # list of ops (copy_ s7)
        k = 0
        n = len(R)
        events = []  # ordered list of items: ('push', op) / ('flush', dict) / ('limitwait', ev)
        while k < n:
            d = R[k]
            if d['type'] == 'op' and d['stream'] == 7 and d['name'] == 'aten::copy_':
                events.append(('push', d)); k += 1; continue
            if d['type'] == 'event_record' and d['stream'] == 7 and k + 1 < n and R[k+1]['type'] == 'event_wait' and R[k+1]['stream'] == 20 and R[k+1]['event'] == d['event']:
                f = dict(start_seq=d['seq'], ops=[])
                k += 2
                # record s20, wait s7
                assert R[k]['type'] == 'event_record' and R[k]['stream'] == 20, R[k]
                assert R[k+1]['type'] == 'event_wait' and R[k+1]['stream'] == 7 and R[k+1]['event'] == R[k]['event'], R[k+1]
                k += 2
                f['div'] = None; f['cat'] = None; f['ar'] = None; f['post'] = []
                while k < n:
                    d = R[k]
                    if d['type'] == 'op' and d['stream'] == 20 and d['name'] == 'aten::div_' and f['ar'] is None:
                        f['div'] = d
                    elif d['type'] == 'op' and d['stream'] == 20 and d['name'] == 'aten::cat' and f['ar'] is None:
                        f['cat'] = d
                    elif d['type'] == 'event_record' and d['stream'] == 20 and f['ar'] is None:
                        f['nccl_pre_ev'] = d['event']
                    elif d['type'] == 'event_wait' and d['stream'] == 16 and f['ar'] is None:
                        pass
                    elif d['type'] == 'op' and d['stream'] == 16 and d['name'] == 'nccl::all_reduce':
                        f['ar'] = d
                    elif d['type'] == 'event_record' and d['stream'] == 16:
                        f.setdefault('ar_events', []).append(d['event'])
                    elif d['type'] == 'op' and d['stream'] == 20 and f['ar'] is not None:
                        f['post'].append(d)
                    else:
                        break
                    k += 1
                events.append(('flush', f))
                continue
            if d['type'] == 'event_wait' and d['stream'] == 7:
                events.append(('limitwait', d)); k += 1; continue
            k += 1
        out[step] = dict(events=events, complete=st['complete'])
    return out

if __name__ == "__main__":
    for r in range(4):
        P = parse_rank(r)
        for step, st in P.items():
            ev = st['events']
            np_ = sum(1 for e in ev if e[0] == 'push')
            nf = sum(1 for e in ev if e[0] == 'flush')
            nl = sum(1 for e in ev if e[0] == 'limitwait')
            print(r, step, st['complete'], 'pushes', np_, 'flushes', nf, 'limitwaits', nl)
