import pickle
res=pickle.load(open('weights.pkl','rb'))
def rel(a,b):
    # relation of interval a to b: '<' a ends before b starts, '>' a starts after b ends, 'x' overlap
    if a['t_end_us']<b['t_start_us']: return '<'
    if a['t_start_us']>b['t_end_us']: return '>'
    return 'x'
for r in range(4):
    for s in range(8):
        row=[]
        for b in range(6):
            v=res[(r,s,b)]
            row.append(rel(v['fc2w_push'],v['fc1_mmw'])+rel(v['fc2w_push'],v['fc1_clone']))
        print(r,s,' '.join(row))
