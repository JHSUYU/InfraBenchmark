import sys,json; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import *; from push import pushes; from names import push_names
NAMES=push_names()
def fcinfo(r):
    recs=load(r); ops=build(recs)
    bys={x['seq']:x for x in recs}
    ps=pushes(recs)
    out=[]
    for n,(i,c) in enumerate(ps):
        step=n//82; name=NAMES[n%82]
        # producer ops: s7 ops before record index i
        prev=[x for x in recs[:i] if x['type']=='op' and x['stream']==7][-6:]
        out.append(dict(step=step,name=name,copy=c,prev=prev,rec_seq=recs[i]['seq']))
    return out,recs,ops
if __name__=='__main__':
    r=int(sys.argv[1])
    out,recs,ops=fcinfo(r)
    for e in out:
        if 'fc' in e['name'] and e['name'].endswith('weight') or 'in_proj_weight' in e['name']:
            p=e['prev']
            c=e['copy']
            print(f"s{e['step']} {e['name']:<28s} copy[{c['t_start_us']:.0f},{c['t_end_us']:.0f}] prod:", ' '.join(f"{x['name'].split('::')[1]}[{x['t_start_us']:.0f},{x['t_end_us']:.0f}]" for x in p[-4:]))
