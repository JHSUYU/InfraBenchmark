import sys
from build import build
def fmt(op): return '[%s-%s sub%s]'%(op['t_start_us'],op['t_end_us'],op['t_submit_us'])
def show(r,st,k):
    recs,out=build(r)
    chs=out[st]
    names='ABCDEFGHIJ'
    ci=names.index(k)
    c=chs[ci]
    print(f'== rank {r} step {st} chunk {k} N={c["N"]}')
    for p in c['P']:
        print('  P',p['param'],p['off'],p['n'],fmt(p['op']))
    print('  flush host start',c['flush_host_start'])
    print('  D',fmt(c['D']))
    if c['C']: print('  C',fmt(c['C']))
    print('  AR',fmt(c['AR']), 'inplace' if not c['C'] else 'onflat')
    for s,op in c['B']: print('  B span P%d off=%d n=%d'%(s[0],s[1],s[2]),fmt(op))
    for n,off,op in c['K']: print('  K',n,off,fmt(op))
    last=c['flush_rec'][-1]
    print('  last flush rec', last.get('t_us',last.get('t_submit_us')))
if __name__=='__main__':
    r=int(sys.argv[1]);st=int(sys.argv[2])
    for k in sys.argv[3]:
        show(r,st,k)
