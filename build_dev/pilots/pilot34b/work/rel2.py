import pickle
res=pickle.load(open('weights.pkl','rb'))
def rel(a,b):
    if a['t_end_us']<b['t_start_us']: return '<'
    if a['t_start_us']>b['t_end_us']: return '>'
    return 'x'
print("fc1 push vs next block fc2 mmw / clone")
for r in range(4):
    for s in range(8):
        row=[]
        for b in range(6):
            v=res[(r,s,b)]
            if b>0:
                n=res[(r,s,b-1)]
                row.append(rel(v['fc1w_push'],n['fc2_mmw'])+rel(v['fc1w_push'],n['fc2_clone']))
            else: row.append('--')
        print(r,s,' '.join(row))
