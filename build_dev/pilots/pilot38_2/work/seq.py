import json,sys
rank=int(sys.argv[1]); step=int(sys.argv[2])
recs=[json.loads(l) for l in open(f'app/trace/rank{rank}.jsonl')]
starts=[i for i,r in enumerate(recs) if r['type']=='op' and r['name']=='aten::nll_loss_forward']
ends=[i for i,r in enumerate(recs) if r['type']=='op' and r['name']=='aten::_foreach_add_']
a=starts[step]; b=ends[step]
out=[]
i=a
while i<b:
    r=recs[i]
    if r['type']=='event_record' and r['stream']==7 and i+1<len(recs) and recs[i+1]['type']=='event_wait' and recs[i+1]['stream']==22 and recs[i+1]['event']==r['event']:
        # push
        j=i+2
        # find next s22 op
        cp=None
        k=j
        while k<b:
            q=recs[k]
            if q['type']=='op' and q['stream']==22:
                if q['name']=='aten::copy_': cp=q
                break
            if q['type']=='event_record' and q['stream']==7 and recs[k+1]['type']=='event_wait' and recs[k+1]['stream']==22: break
            k+=1
        out.append(('PUSH',r['seq'],cp['seq'] if cp else None))
        i+=2; continue
    if r['type']=='op' and r['stream']==22 and r['name'] in ('aten::cat','aten::div_'):
        if r['name']=='aten::cat':
            out.append(('FLUSHcat',r['seq'])); i+=2; continue
        out.append(('FLUSH',r['seq'])); i+=1; continue
    if r['type']=='op' and r['stream']==7 and r['name'] in ('aten::mm','aten::copy_','aten::cat','aten::embedding_dense_backward','aten::add','aten::clone','aten::bmm','aten::baddbmm'):
        out.append(('s7 '+r['name'],r['seq']))
    i+=1
for o in out: print(o)
