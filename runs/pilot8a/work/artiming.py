from build import build
names='ABCDEFGHIJ'
for r in range(4):
    recs,out=build(r)
    for st,chs in out.items():
        row=[]
        for ci in range(9):
            c=chs[ci]; n=chs[ci+1]
            lastrec=max([d.get('t_us',d.get('t_submit_us')) for d in c['flush_rec']])
            firstP=n['P'][0]['op']['t_submit_us'] if n['P'] else None
            ar_end=c['AR']['t_end_us']
            if firstP is None: rel='J'
            elif ar_end<lastrec: rel='done'
            elif ar_end>firstP: rel='pend'
            else: rel='AMBIG'
            row.append('%s%s:%s'%(c['name'],'m' if c['C'] else 's',rel))
        print(r,st,' '.join(row))
