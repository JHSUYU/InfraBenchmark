import json,sys
def load(r):
    return [json.loads(l) for l in open(f'/tmp/claude-15537507/s/242905464494/scratchpad/pilot11a/app/trace/rank{r}.jsonl')]
def micro_segments(recs):
    idx=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::embedding']
    idx.append(len(recs))
    return [(idx[k],idx[k+1]) for k in range(len(idx)-1)]
if __name__=='__main__':
    r=int(sys.argv[1])
    recs=load(r)
    for m,(a,b) in enumerate(micro_segments(recs)):
        seg=recs[a:b]
        out=[]; ncopy=0; cur=None
        for x in seg:
            if x['type']=='op' and x['stream']==7 and x['name']=='aten::copy_' and x['kernels']==['Memcpy DtoD']:
                ncopy+=1
            if x['type']=='op' and x['stream']==20 and x['name']=='aten::div_':
                cur={'pre':ncopy,'cat':0,'d2d':0,'h2d':[],'d2h':[],'other':[]}; out.append(cur); ncopy=0
            elif cur is not None and x['type']=='op' and x['stream'] in (20,24):
                n=x['name']; k=x['kernels']
                if n=='aten::cat': cur['cat']+=1
                elif n=='aten::copy_' and k==['Memcpy DtoD'] and x['stream']==20: cur['d2d']+=1
                elif n=='aten::copy_' and k==['Memcpy HtoD']: cur['h2d'].append(int(x['t_end_us']-x['t_start_us']))
                elif n=='aten::copy_' and k==['Memcpy DtoH']: cur['d2h'].append(int(x['t_end_us']-x['t_start_us']))
                elif n in ('aten::add_',): pass
                else: cur['other'].append(n.replace('aten::',''))
        print(f'micro {m} seq {a}-{b} trailing s7 copies {ncopy}')
        for f in out:
            print('   ',f['pre'],'cat' if f['cat'] else '   ', 'd2d',f['d2d'],'h2d',f['h2d'],'d2h',f['d2h'], ' '.join(sorted(set(f['other']))))
