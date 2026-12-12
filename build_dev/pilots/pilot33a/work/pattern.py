from variants import *
for vn,kw in variants.items():
    print('==',vn)
    for r in range(4):
        res=sim.run(r,data=datas[r],**kw)
        R={(x['step'],x['victim']):x['verdict'][0] for x in res}
        lines=[]
        for s in range(8):
            l=''
            for k in range(5,-1,-1): l+=R[(s,f'G_fc2_{k}')]+R[(s,f'G_fc1_{k}')]+' '
            lines.append(l)
        print(' r%d '%r+' | '.join(lines))
