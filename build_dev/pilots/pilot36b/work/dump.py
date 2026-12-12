import json,sys
r=int(sys.argv[1]); step=int(sys.argv[2])
recs=[json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
emb=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::embedding']
# step k: from some point before emb[k]; use 'aten::_foreach_add_' as end of step
ends=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::_foreach_add_']
start = 0 if step==0 else ends[step-1]+1
end = ends[step] if step < len(ends) else len(recs)
# extend to include post-step stuff until next step's first op? print until next start
end2 = ends[step+1] if step+1<len(ends) else len(recs)
lo=int(sys.argv[3]) if len(sys.argv)>3 else start
hi=int(sys.argv[4]) if len(sys.argv)>4 else end+60
for x in recs[lo:hi]:
    if x['type']=='op':
        print(f"{x['seq']:6d} op  s{x['stream']:<3d} {x['name']:<36s} sub={x['t_submit_us']:.0f} [{x['t_start_us']:.0f},{x['t_end_us']:.0f}] {x['kernels'][0][:40] if x['kernels'] else ''}{' +%d'%(len(x['kernels'])-1) if len(x['kernels'])>1 else ''}")
    else:
        print(f"{x['seq']:6d} {x['type']:<13s} s{x.get('stream','-')} ev={x.get('event','-')} t={x['t_us']}")
