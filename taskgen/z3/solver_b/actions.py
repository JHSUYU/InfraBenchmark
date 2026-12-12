"""Extract large-pool (stream 7) allocator actions from a rank's trace.

Each action: dict(kind='malloc'|'free'|'dfree', tag, size, t (host time), done (GPU completion for dfree), info)
"""
import sys
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/p382dbg/../work')
from lab import NAMES, load, steps, pushes

S = 286720 * 4
W = 307200 * 4
T = 327680 * 4
P = ((1565520 * 4 + 511) // 512) * 512
CHUNK = 286720

NUMEL = {}
for n in NAMES:
    if n == 'out_bias': v = 1024
    elif n.startswith('ln_f'): v = 320
    elif n == 'pos': v = 10240
    elif n == 'tok.weight': v = 327680
    elif n.endswith('fc2.weight') or n.endswith('fc1.weight'): v = 286720
    elif n.endswith('fc2.bias'): v = 320
    elif n.endswith('fc1.bias'): v = 896
    elif n.endswith('in_proj_weight'): v = 307200
    elif n.endswith('in_proj_bias'): v = 960
    elif n.endswith('out_proj.weight'): v = 102400
    elif n.endswith('out_proj.bias'): v = 320
    else: v = 320
    NUMEL[n] = v


def frontiers(recs):
    """For each record index, completion time of each stream's work enqueued before it."""
    front = {}
    ev_done = {}
    out = []
    for i, r in enumerate(recs):
        out.append(dict(front))
        t = r['type']
        if t == 'op':
            s = r['stream']
            front[s] = max(front.get(s, 0), r['t_end_us'])
        elif t == 'event_record':
            ev_done[r['event']] = front.get(r['stream'], 0)
        elif t == 'event_wait':
            s = r['stream']
            front[s] = max(front.get(s, 0), ev_done.get(r['event'], 0))
    return out


def param_reduce_records(recs, a, b):
    res = []
    for i in range(a, b):
        r = recs[i]
        if r['type'] == 'event_record' and r['stream'] == 22:
            nx = recs[i + 1]
            if nx['type'] == 'event_wait' and nx['stream'] == 26 and nx['event'] == r['event']:
                continue
            res.append(i)
    return res


def extract(rank):
    recs = load(rank)
    fr = frontiers(recs)
    st = steps(recs)
    starts = [x[0] for x in st]
    acts = []
    fid = [0]
    def newF():
        fid[0] += 1
        return f'F{fid[0]}'
    curF = 'Finit'
    for si, (a, e) in enumerate(st):
        b = starts[si + 1] if si + 1 < len(starts) else len(recs)
        # backward start
        im = next(i for i in range(a, e) if recs[i]['type'] == 'op' and recs[i]['name'] == 'aten::mean')
        t0 = recs[im]['t_submit_us'] + 1
        f0 = newF()
        acts.append(dict(kind='malloc', tag=f0, size=S, t=t0, step=si, info='buf_0'))
        acts.append(dict(kind='free', tag=curF, t=t0 + 0.1, step=si, info='old flat buffer'))
        curF = f0
        F0 = f0
        # logits grad weight
        il = next(i for i in range(im, e) if recs[i]['type'] == 'op' and recs[i]['name'] == 'aten::_log_softmax_backward_data')
        mms = [i for i in range(il, e) if recs[i]['type'] == 'op' and recs[i]['name'] == 'aten::mm' and recs[i]['stream'] == 7][:2]
        acts.append(dict(kind='malloc', tag=f'Mtok{si}', size=T, t=recs[mms[1]]['t_submit_us'] - 0.5, step=si, op=mms[1], info='logits grad_weight'))
        ps = pushes(recs, a, e)
        assert len(ps) == 82
        prr = param_reduce_records(recs, a, e)
        pri = 0
        queue = []  # list of names
        prev_idx = mms[1]
        for (pidx, cidx), name in zip(ps, NAMES):
            # large allocations computed before this push
            hookM = None
            if name.endswith('fc2.weight') or name.endswith('fc1.weight'):
                ops = [i for i in range(prev_idx + 1, pidx) if recs[i]['type'] == 'op' and recs[i]['stream'] == 7]
                cp = [i for i in ops if recs[i]['name'] == 'aten::copy_' and 'elementwise' in recs[i]['kernels'][0]][-1]
                mm = [i for i in ops if recs[i]['name'] == 'aten::mm' and i < cp][-1]
                acts.append(dict(kind='malloc', tag=f'M:{name}:{si}', size=S, t=recs[mm]['t_submit_us'] - 0.5, step=si, op=mm, info='grad_weight mm'))
                acts.append(dict(kind='malloc', tag=f'C:{name}:{si}', size=S, t=recs[cp]['t_submit_us'] - 0.5, step=si, op=cp, info='AccumulateGrad clone'))
                hookM = f'M:{name}:{si}'
                gradtag = f'C:{name}:{si}'
            elif name.endswith('in_proj_weight'):
                ops = [i for i in range(prev_idx + 1, pidx) if recs[i]['type'] == 'op' and recs[i]['stream'] == 7 and recs[i]['name'] == 'aten::cat']
                c1, c2 = ops[-2], ops[-1]
                d1 = recs[c1]['t_end_us'] - recs[c1]['t_start_us']
                d2 = recs[c2]['t_end_us'] - recs[c2]['t_start_us']
                cw = c2 if d2 >= d1 else c1
                acts.append(dict(kind='malloc', tag=f'Win:{name}:{si}', size=W, t=recs[cw]['t_submit_us'] - 0.5, step=si, op=cw, info='in_proj grad cat'))
                gradtag = f'Win:{name}:{si}'
            elif name == 'tok.weight':
                ops = [i for i in range(prev_idx + 1, pidx) if recs[i]['type'] == 'op' and recs[i]['stream'] == 7]
                ie = [i for i in ops if recs[i]['name'] == 'aten::embedding_dense_backward'][-1]
                ia = [i for i in ops if recs[i]['name'] == 'aten::add' and i > ie][0]
                ic = [i for i in ops if recs[i]['name'] == 'aten::copy_' and i > ia][0]
                acts.append(dict(kind='malloc', tag=f'E{si}', size=T, t=recs[ie]['t_submit_us'] - 0.5, step=si, op=ie, info='embedding grad'))
                acts.append(dict(kind='malloc', tag=f'A{si}', size=T, t=recs[ia]['t_submit_us'] - 0.5, step=si, op=ia, info='tok grad sum'))
                acts.append(dict(kind='free', tag=f'Mtok{si}', t=recs[ia]['t_submit_us'] - 0.4, step=si))
                acts.append(dict(kind='free', tag=f'E{si}', t=recs[ia]['t_submit_us'] - 0.3, step=si))
                acts.append(dict(kind='malloc', tag=f'Ctok{si}', size=T, t=recs[ic]['t_submit_us'] - 0.5, step=si, op=ic, info='tok AccumulateGrad clone'))
                hookM = f'A{si}'
                gradtag = f'Ctok{si}'
            else:
                gradtag = None
            prev_idx = pidx

            def do_flush():
                nonlocal pri, curF, queue
                ri = prr[pri]; pri += 1
                t = recs[ri]['t_us']
                done = fr[ri + 1].get(22, 0)
                used = any(NUMEL[q] <= CHUNK for q in queue)
                unpacked = [q for q in queue if NUMEL[q] > CHUNK]
                if used:
                    nf = newF()
                    acts.append(dict(kind='malloc', tag=nf, size=S, t=t + 0.5, step=si, info=f'new flat buffer after flush of {queue}'))
                    if curF != F0:
                        acts.append(dict(kind='dfree', tag=curF, t=t + 0.6, done=done, step=si, info='old flat buffer (record_stream s22)'))
                    curF = nf
                for q in unpacked:
                    if q.endswith('in_proj_weight'):
                        acts.append(dict(kind='dfree', tag=f'Win:{q}:{si}', t=t + 0.7, done=done, step=si))
                    elif q == 'tok.weight':
                        acts.append(dict(kind='dfree', tag=f'Ctok{si}', t=t + 0.7, done=done, step=si))
                queue = []
                return t
            # flush #1
            qn = sum(NUMEL[q] for q in queue)
            tl = None
            if qn + NUMEL[name] > CHUNK and qn > 0:
                tl = do_flush()
            qn = sum(NUMEL[q] for q in queue)
            packed = qn + NUMEL[name] <= CHUNK
            if packed:
                assert cidx is not None, (name, si)
                if gradtag is not None and gradtag.startswith('C:'):
                    acts.append(dict(kind='free', tag=gradtag, t=recs[cidx]['t_submit_us'] + 0.5, step=si, info='grad freed after packing copy', copy=cidx, param=name))
            else:
                assert cidx is None, (name, si)
            queue.append(name)
            if sum(NUMEL[q] for q in queue) >= CHUNK:
                tl = do_flush()
            if hookM is not None:
                tt = (tl if tl is not None else recs[pidx]['t_us']) + 0.9
                acts.append(dict(kind='free', tag=hookM, t=tt, step=si, info='hook arg released'))
        assert pri == len(prr), (rank, si, pri, len(prr))
        # end of optimizer.backward: buf_0 released (record_stream s22 was applied)
        last = prr[-1]
        acts.append(dict(kind='dfree', tag=F0, t=recs[last]['t_us'] + 1.0, done=fr[last + 1].get(22, 0), step=si, info='buf_0 released'))
        # optimizer step: flatten -> P
        ic = next(i for i in range(e - 30, e + 1) if recs[i]['type'] == 'op' and recs[i]['name'] == 'aten::cat' and recs[i]['stream'] == 7)
        acts.append(dict(kind='malloc', tag=f'P{si}', size=P, t=recs[ic]['t_submit_us'] - 0.5, step=si, op=ic, info='flattened grads'))
        icp = next(i for i in range(e, e + 5) if recs[i]['type'] == 'op' and recs[i]['name'] == 'aten::copy_' and recs[i]['stream'] == 7)
        acts.append(dict(kind='free', tag=f'P{si}', t=recs[icp]['t_submit_us'] + 0.5, step=si))
    acts.sort(key=lambda x: x['t'])
    return recs, acts


if __name__ == '__main__':
    rank = int(sys.argv[1])
    recs, acts = extract(rank)
    for x in acts[:120]:
        print({k: v for k, v in x.items()})
