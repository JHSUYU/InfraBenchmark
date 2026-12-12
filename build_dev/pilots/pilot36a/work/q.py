import sys,json; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from races import *
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/app/questions.json'))
def info(r,step,name):
    res,recs,ops=analyze(r)
    s7=[o for o in ops if o['stream']==7]
    for e in res:
        if e['step']==step and e['name']==name:
            c=e['copy']
            print(f"rank{r} step{step} {name}: push copy seq{c['seq']} {c['name']} sub={c['t_submit_us']} [{c['t_start_us']},{c['t_end_us']}]")
            # list the s7 ops after copy issue up to 40, marking hb
            later=[o for o in s7 if o['seq']>c['seq']][:45]
            for o in later:
                flag='HB' if hb(c,o) else ('EARLY' if o['t_start_us']<c['t_end_us'] else 'after')
                print(f"     s7 {o['seq']} {o['name']:<34s} [{o['t_start_us']},{o['t_end_us']}] {flag} {o['kernels'][0][:30]}")
            return
if __name__=='__main__':
    r,step,name=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    info(r,step,name)
