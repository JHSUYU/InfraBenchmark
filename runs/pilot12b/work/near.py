from sim import run
for r in range(4):
    ev,A=run(r)
    gaps=[]
    for i,k in enumerate(ev):
        for j in ev[i+1:]:
            if j['m']!=k['m']: break
            a0,a1=k['ptr'],k['ptr']+k['nbytes']; b0,b1=j['ptr'],j['ptr']+j['nbytes']
            if max(a0,b0)>=min(a1,b1): continue
            c=j['copy']; ad=k['add']
            g1=ad['t_start_us']-c['t_end_us']   # >0 => copy before add
            g2=c['t_start_us']-ad['t_end_us']   # >0 => copy after add
            gaps.append((min(abs(g1),abs(g2)) if (g1>0 or g2>0) else -1, g1,g2,k['m'],k['p'],j['p']))
    gaps.sort()
    print('rank',r)
    for g in gaps[:8]: print('  ',g)
