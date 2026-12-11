import json,sys
f=sys.argv[1]
recs=[json.loads(l) for l in open(f)]
# print compact: stream-7 copies as 'c', compute ops as names abbreviated, flush markers, stream20/16 ops
out=[]
for r in recs:
    t=r['type']
    if t=='op':
        s=r['stream']; n=r['name'].replace('aten::','').replace('nccl::','N:')
        if s==7 and n=='copy_': out.append('c')
        elif s==7: out.append(n[:6])
        else: out.append('%d:%s'%(s,n))
    elif t=='event_record': out.append('ER%d/%d'%(r['stream'],r['event']))
    elif t=='event_wait': out.append('EW%d/%d'%(r['stream'],r['event']))
    else: out.append(t)
print(' '.join(out))
