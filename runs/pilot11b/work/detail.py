import sys
from race import build
from params import SIZE
def show(r, step, mbs, name):
    res,own_order,segs=build(r)
    for st,mb,items in res:
        if st!=step or mb not in mbs: continue
        if items is None: print(f'  r{r} s{st} mb{mb}: no accumulation'); continue
        j=[i for i,it in enumerate(items) if it['name']==name][0]
        it=items[j]; a=it['A']
        print(f"  r{r} s{st} mb{mb} {name} part={it['part']} C={it['C']['t_start_us']}-{it['C']['t_end_us']} A(sub {a['t_submit_us']})={a['t_start_us']}-{a['t_end_us']}")
        for k in range(j+1,min(len(items),j+6)):
            c=items[k]['C']
            print(f"      later C {items[k]['name']:<28} n={items[k]['size']:>7} sub={c['t_submit_us']} {c['t_start_us']}-{c['t_end_us']}  gap(Cstart-Aend)={c['t_start_us']-a['t_end_us']}")
for spec in sys.argv[1:]:
    r,step,mbs,name=spec.split(':')
    show(int(r),int(step),[int(x) for x in mbs.split(',')],name)
