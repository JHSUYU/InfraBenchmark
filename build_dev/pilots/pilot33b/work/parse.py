import json,sys,collections
def names():
    L=['out_bias','ln_f.weight','ln_f.bias']
    for k in range(5,-1,-1):
        b=f'blocks.{k}.'
        L+= [b+'fc2.weight',b+'fc2.bias',b+'fc1.weight',b+'fc1.bias',b+'ln2.weight',b+'ln2.bias',
             b+'attn.in_proj_weight',b+'attn.in_proj_bias',b+'attn.out_proj.weight',b+'attn.out_proj.bias']
        if k>0: L.append(b+'sink')
        L+=[b+'ln1.weight',b+'ln1.bias']
    L+=['pos','tok.weight']
    return L
NAMES=names()
assert len(NAMES)==82
def load(rank):
    return [json.loads(l) for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot33b/app/trace/rank{rank}.jsonl')]
def parse(rank):
    R=load(rank)
    # step boundaries: aten::embedding on s7 marks forward start
    step=-1
    pushes=[]  # dict(step, idx, name, rec_seq, wait_seq, copy op or None)
    pending_rec={}  # event -> record on s7
    last_s7_rec={}
    i=0
    cur=None
    stepstart=[]
    for idx,r in enumerate(R):
        if r['type']=='op' and r['name']=='aten::embedding':
            step+=1; stepstart.append(idx); pcount=0
        if r['type']=='event_record' and r['stream']==7:
            last_s7_rec[r['event']]=r
        if r['type']=='event_wait' and r['stream']==22 and r['event'] in last_s7_rec:
            # a push (or other s7->s22 wait)
            cur={'step':step,'wait':r,'rec':last_s7_rec[r['event']],'copy':None,'ridx':idx}
            pushes.append(cur)
            continue
        if r['type']=='op' and r['stream']==22:
            if cur is not None and cur['copy'] is None and r['name']=='aten::copy_' and not cur.get('closed'):
                cur['copy']=r
            if cur is not None: cur['closed']=True
    return R,pushes,stepstart
if __name__=='__main__':
    for rank in range(4):
        R,P,S=parse(rank)
        per=collections.Counter(p['step'] for p in P)
        print(rank,per)
