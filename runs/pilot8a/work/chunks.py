import json,sys,re
def load(r):
    return [json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
for r in range(4):
    recs=load(r)
    toks=[]
    for k,d in enumerate(recs):
        t=d['type']
        if t=='op':
            n=d['name'].split('::')[1]
            if n=='embedding': toks.append('\nFWD@%d'%d['seq'])
            elif n=='all_gather_into_tensor': toks.append('ALLGATHER')
            elif d['stream']==7 and n=='copy_' and d['kernels']==['Memcpy DtoD']: toks.append('c7')
            elif d['stream'] in (16,20): toks.append(n+str(d['stream']))
            elif n in ('nll_loss_backward',): toks.append('BWD')
        elif t=='sync_device': toks.append('SYNCDEV')
        elif t=='event_record' and d['stream']==7 and k+1<len(recs) and recs[k+1]['type']=='event_wait' and recs[k+1]['stream']==20:
            toks.append('\n  FLUSH@%d:'%d['seq'])
    s=' '.join(toks)
    s=re.sub(r'(c7 )+',lambda m:'c7x%d '%(m.group(0).count('c7')),s)
    s=re.sub(r'(copy_20 )+',lambda m:'copy20x%d '%(m.group(0).count('copy_20')),s)
    print('RANK',r); print(s)
