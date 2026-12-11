from parse import parse
for r in range(4):
    M=parse(r)
    cnt=0; ex=[]
    for m,mb in enumerate(M):
        accs=[a for f in mb['flushes'] for a in f['accs']]
        for i,k in enumerate(accs):
            for j in accs[i+2:]:
                c=j['copy']; ad=k['add']
                if not (c['t_end_us']<ad['t_start_us'] or c['t_start_us']>ad['t_end_us']):
                    cnt+=1; ex.append((m,i,accs.index(j),c['t_start_us'],c['t_end_us'],ad['t_start_us'],ad['t_end_us']))
    print(r,cnt,ex[:10])
