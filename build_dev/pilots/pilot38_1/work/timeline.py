from parse import *
import sys
def fmt(d): return f"[{d['t_start_us']:.1f}-{d['t_end_us']:.1f}]"
def show(r,k):
    S=steps(load(r)); bw,fl,hk,ev=analyze(S[k])
    hi=0
    for j,f in enumerate(fl):
        b=buckets[j]
        print(f"== rank {r} step {k} flush {j+1} (bucket {j+1}: {len(b)} params) host t={f['start']['t_us']}")
        for d in f['ops']:
            if d['type']=='op':
                print(f"     s{d['stream']} {d['name']:22s} {fmt(d)} sub={d['t_submit_us']}")
            else:
                print(f"     s{d['stream']} {d['type']} ev={d['event']} t={d['t_us']}")
        # hooks after this flush belong to bucket j+2's params? no: hooks between flush j and flush j+1 belong to bucket j+1
        nb = buckets[j+1] if j+1<len(buckets) else []
        h_end = fl[j+1]['hooks_before'] if j+1<len(fl) else len(hk)
        bo=0
        for idx in range(f['hooks_before'], h_end):
            n=order[idx]; 
            # offset of n within its bucket
            for bb in buckets:
                if n in bb:
                    o=0
                    for m in bb:
                        if m==n: break
                        o+=numel[m]
            d=hk[idx]
            print(f"   H s7 copy {n:30s} [{o:7d},{o+numel[n]:7d}) {fmt(d)} sub={d['t_submit_us']}")
if __name__=='__main__':
    show(int(sys.argv[1]),int(sys.argv[2]))
