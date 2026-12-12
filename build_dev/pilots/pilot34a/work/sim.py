import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot34a/work')
from events import *
from alloc import Allocator
MB=1048576
STEPS={}
def get_steps(r):
    if r not in STEPS: STEPS[r]=steps(load(r))
    return STEPS[r]

def run(r, layout, verbose=False, start_step=0):
    A=Allocator(verbose=verbose)
    layout(A)
    st=get_steps(r)
    results={}  # (step,name)->(verdict, details)
    prev_last='B0init'
    for si in range(start_step,8):
        acts,info,last=extract(st[si],si)
        ren=lambda tag: prev_last if tag=='B_init' else tag
        watch=[]  # (name, addr, end, read_op)
        for z in acts:
            t,kind,tag=z[0],z[1],ren(z[2])
            if kind=='alloc':
                size=SZ[z[3]]; op=z[4]
                b=A.malloc(size,tag,t)
                for w in watch:
                    nm,a0,a1,rd,hits=w
                    if b.addr<a1 and b.addr+b.size>a0:
                        hits.append((tag,op))
            elif kind=='free':
                b=A.bytag[tag]
                if tag.startswith('grad:') and ('fc1.weight' in tag or 'fc2.weight' in tag):
                    nm=tag[5:]
                    rd=info[nm]['copy']
                    watch.append([nm,b.addr,b.addr+b.size,rd,[]])
                A.free(tag,t)
            elif kind=='dfree':
                A.free(tag,t,z[3])
        for nm,a0,a1,rd,hits in watch:
            verdict='correct'; det=[]
            for tag,op in hits:
                if op is None: det.append((tag,'nowrite')); continue
                if op['t_end_us']<=rd['t_start_us']:
                    verdict='wrong'; det.append((tag,op['name'],op['seq'],'before'))
                elif op['t_start_us']>=rd['t_end_us']:
                    det.append((tag,op['name'],op['seq'],'after'))
                else:
                    if verdict!='wrong': verdict='unknown'
                    det.append((tag,op['name'],op['seq'],'overlap'))
            results[(si,nm)]=(verdict,det)
        prev_last=last
    return results,A

def layout1(A):
    seg1=A.add_segment(0,20*MB)
    A.place(seg1,0,6262080,'persist_fp16')
    A.place(seg1,6262080,6262080,'persist_master')
    A.place(seg1,12524160,1146880,'B0init')
    A.place(seg1,12524160+1146880,6262080,'persist_gradpart')
    A.add_segment(100*MB,20*MB)
