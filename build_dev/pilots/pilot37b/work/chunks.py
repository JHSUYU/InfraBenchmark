import json,sys
TR='/tmp/claude-15537507/s/895465372081/scratchpad/pilot37b/app/trace'
def load(r):
    return [json.loads(l) for l in open(f'{TR}/rank{r}.jsonl')]
for r in range(4):
    recs=load(r)
    out=[]
    step=None
    cur=[]
    # summarize sequence of tokens
    toks=[]
    for x in recs:
        if x['type']=='op':
            n=x['name'].replace('aten::','').replace('nccl::','N:')
            if x['stream']==7 and n=='copy_': toks.append('c')
            elif x['stream']==20 and n=='copy_': toks.append('C')
            elif x['stream']==20 and n=='div_': toks.append(' D')
            elif x['stream']==20 and n=='cat': toks.append('K')
            elif n=='N:all_reduce': toks.append('R')
            elif n=='embedding': toks.append('\nEMB ')
            elif n=='embedding_dense_backward': toks.append(' EBWD ')
            elif n=='N:all_gather_into_tensor': toks.append(' AG ')
            elif x['stream']!=7: toks.append(f"[{n}@{x['stream']}]")
        elif x['type']=='sync_device': toks.append(' SD ')
        elif x['type']=='sync_stream': toks.append(f" SS{x['stream']} ")
    s=''.join(toks)
    print('RANK',r); print(s[:6000]); print()
