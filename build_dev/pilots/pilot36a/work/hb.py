import json
BASE='/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/app/trace/'
def load(r):
    return [json.loads(l) for l in open(f'{BASE}rank{r}.jsonl')]

def build(recs):
    """Vector clocks. For each stream keep list of ops; vc per op: dict stream->count of ops on that stream that must be done before this op starts."""
    streams={}
    cur={}     # stream -> current vc (requirements for next op on that stream), includes own count
    host={}    # host-known completed requirements (from syncs) -> applies to all later issued work
    ev={}      # event -> vc snapshot at record
    opcount={}
    ops=[]
    def merge(a,b):
        r=dict(a)
        for k,v in b.items():
            if r.get(k,-1)<v: r[k]=v
        return r
    for x in recs:
        t=x['type']
        if t=='op':
            s=x['stream']
            vc=merge(cur.get(s,{}),host)
            idx=opcount.get(s,0)
            vc[s]=idx  # ops 0..idx-1 on s precede
            x['_vc']=vc; x['_idx']=idx
            opcount[s]=idx+1
            nv=dict(vc); nv[s]=idx+1
            cur[s]=nv
            ops.append(x)
        elif t=='event_record':
            s=x['stream']
            vc=merge(cur.get(s,{}),host)
            vc[s]=opcount.get(s,0)
            ev[x['event']]=vc
        elif t=='event_wait':
            s=x['stream']
            cur[s]=merge(merge(cur.get(s,{}),host),ev.get(x['event'],{}))
        elif t=='sync_stream':
            s=x['stream']
            host=merge(host,merge(cur.get(s,{}),{s:opcount.get(s,0)}))
        elif t=='sync_device':
            for s in list(opcount):
                host=merge(host,merge(cur.get(s,{}),{s:opcount.get(s,0)}))
        elif t=='sync_event':
            host=merge(host,ev.get(x['event'],{}))
    return ops

def hb(a,b):
    """a happens-before b (a finished before b started guaranteed)"""
    return b['_vc'].get(a['stream'],-1) > a['_idx']
