import json,sys
f=sys.argv[1]; a=int(sys.argv[2]); b=int(sys.argv[3])
recs=[json.loads(l) for l in open(f)]
line=[]
for r in recs[a:b]:
    t=r['type']
    if t=='op':
        nm=r['name'].replace('aten::','').replace('nccl::','N:')
        if r['stream']==7 and nm!='copy_':
            line.append(nm[:10]); continue
        if line: print('   s7:',' '.join(line)); line=[]
        print(f"{r['seq']:5d} s{r['stream']} {nm} sub={r['t_submit_us']:.0f} [{r['t_start_us']:.0f},{r['t_end_us']:.0f}] d={r['t_end_us']-r['t_start_us']:.0f}")
    else:
        if line: print('   s7:',' '.join(line)); line=[]
        print(f"{r['seq']:5d} {t} s{r.get('stream','')} ev{r.get('event','')} t={r['t_us']}")
if line: print('   s7:',' '.join(line))
