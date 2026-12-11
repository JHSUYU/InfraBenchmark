import json, sys
from parse import load
def analyze(r, mb_index):
    recs=load(r)
    idx=[i for i,x in enumerate(recs) if x['type']=='event_wait' and x['stream']==24]+[len(recs)]
    seg=recs[idx[mb_index]:idx[mb_index+1]]
    out=[]
    pushes=[]
    for x in seg:
        if x['type']=='op' and x['stream']==7 and x['name']=='aten::copy_' and 'DtoD' in x['kernels'][0]:
            pushes.append(x['t_end_us']-x['t_start_us'])
        if x['type']=='op' and x['stream']==20 and x['name']=='aten::div_':
            out.append(('FLUSH npush=%d durs=%s'%(len(pushes),pushes)))
            pushes=[]
        if x['type']=='op' and x['stream'] in (20,24,16):
            out.append('  %s s%d dur=%g %s'%(x['name'],x['stream'],x['t_end_us']-x['t_start_us'],x['kernels'][0][:20]))
        if x['type'] in ('sync_stream','sync_device'):
            out.append('  '+x['type']+' '+str(x.get('stream')))
    out.append('tail pushes %d %s'%(len(pushes),pushes))
    return out
if __name__=='__main__':
    r=int(sys.argv[1]); m=int(sys.argv[2])
    print('\n'.join(analyze(r,m)))
