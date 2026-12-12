import sys; sys.path.insert(0,'.')
from sim import *
Q=[(2,5,'blocks.4.fc2.weight'),(1,2,'blocks.1.fc2.weight'),(1,2,'blocks.2.fc2.weight'),(3,6,'blocks.5.fc2.weight'),
   (1,1,'blocks.3.fc2.weight'),(0,7,'blocks.5.fc1.weight')]
AP=[(0,'blocks.3.fc1.weight'),(1,'blocks.5.fc2.weight'),(2,'blocks.2.fc1.weight'),(5,'blocks.5.fc1.weight'),(7,'blocks.2.fc1.weight')]
def L(seg1_addr, seg2_addr, b0_mode, extra=None):
    def f(A):
        seg1=A.add_segment(seg1_addr,20*MB)
        A.place(seg1,seg1_addr,6262080,'persist_fp16')
        A.place(seg1,seg1_addr+6262080,6262080,'persist_master')
        if b0_mode=='seg1':
            A.place(seg1,seg1_addr+12524160,1146880,'B0init')
            A.place(seg1,seg1_addr+12524160+1146880,6262080,'persist_gradpart')
        else:
            A.place(seg1,seg1_addr+12524160,6262080,'persist_gradpart')
        seg2=A.add_segment(seg2_addr,20*MB)
        if b0_mode=='seg2start': A.place(seg2,seg2_addr,1146880,'B0init')
        if b0_mode=='seg2mid': A.place(seg2,seg2_addr+5*MB,1146880,'B0init')
        if b0_mode=='seg2end': A.place(seg2,seg2_addr+20*MB-1146880,1146880,'B0init')
        if extra: extra(A)
    return f
layouts={
 'L1':L(0,100*MB,'seg1'),
 'L2':L(100*MB,0,'seg1'),
 'L3':L(0,100*MB,'seg2start'),
 'L4':L(0,100*MB,'seg2mid'),
 'L5':L(0,100*MB,'seg2end'),
 'L6':L(100*MB,0,'seg2mid'),
}
for ln,lf in layouts.items():
    R={r:run(r,lf)[0] for r in range(4)}
    print(ln,'LG',[R[r][(si,nm)][0][0] for r,si,nm in Q],'AP',[''.join(R[r][(si,nm)][0][0] for r in range(4)) for si,nm in AP])
