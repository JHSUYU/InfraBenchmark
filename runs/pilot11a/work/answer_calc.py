import sys,json
sys.path.insert(0,"/tmp/claude-15537507/s/242905464494/scratchpad/pilot11a/work")
import model, analyze
Q=json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot11a/app/questions.json'))
def comb(sts):
    if 'wrong' in sts: return 'wrong'
    if 'unknown' in sts: return 'unknown'
    return 'correct'
def kept_status(r,step,mb,name):
    m=step*3+mb
    if step==0 and mb==0: return 'correct(zeros)', analyze.status(r,m,name)[0]
    st,_=analyze.status(r,m,name)
    sts=[st]
    if mb==1:
        st0,_=analyze.status(r,step*3,name)
        if step>0: sts.append('correct' if st0=='noacc' else st0)
    return comb([s if s!='noacc' else 'correct' for s in sts]), [analyze.status(r,step*3+k,name)[0] for k in range(mb+1)]
def handed(r,step,name):
    sts=[]
    for k in range(3):
        m=step*3+k
        st,_=analyze.status(r,m,name)
        if step==0 and k==0: st='correct'
        if st=='noacc': st='correct'
        sts.append(st)
    return comb(sts), [analyze.status(r,step*3+k,name)[0] for k in range(3)]
def run():
    out={'kept':[],'handed_over':[],'applied':[]}
    for e in Q['kept']:
        v,raw=kept_status(e['rank'],e['step'],e['micro_batch'],e['tensor'])
        print('kept',e,v,raw); out['kept'].append((e,v))
    for e in Q['handed_over']:
        v,raw=handed(e['rank'],e['step'],e['tensor'])
        print('handed',e,v,raw); out['handed_over'].append((e,v))
    for e in Q['applied']:
        rs=[r for r in range(4) if model.owned(r,e['tensor'])]
        vs=[handed(r,e['step'],e['tensor']) for r in rs]
        v=comb([x[0] for x in vs])
        print('applied',e,rs,v,vs); out['applied'].append((e,v))
    return out
if __name__=='__main__':
    print('=== LN order: weight then bias')
    run()
    # swap LN order
    o=model.order
    for i in range(len(o)-1):
        if o[i].endswith('ln1.weight') or o[i].endswith('ln2.weight') or o[i]=='ln_f.weight':
            assert o[i+1]==o[i].replace('weight','bias')
    new=[]
    i=0
    while i<len(o):
        if (o[i].endswith('ln1.weight') or o[i].endswith('ln2.weight') or o[i]=='ln_f.weight'):
            new+= [o[i+1],o[i]]; i+=2
        else: new.append(o[i]); i+=1
    o[:]=new
    print('=== LN order: bias then weight')
    run()
