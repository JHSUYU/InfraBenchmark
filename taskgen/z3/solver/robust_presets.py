from events import S,O
from alloc import SEG
def p_isolated_low(A):
    # segment 0: persistent [P1][F0][P2] -> F0 hole isolated; main region in new segments
    A.malloc('P1',O,-3); A.malloc('F0',S,-2); A.malloc('P2',SEG-O-S,-1)
def p_isolated_high(A):
    A.new_segment()   # main free segment first (lower address)
    b=A.new_segment(); # second segment for persistent
    A.malloc('Pbig',SEG,-5)  # fills... (will take seg0 since equal size) 
def p_ohole(A):
    # segment 0: [P1 O][F0 S][free O-S][P3 rest]
    A.malloc('P1',O,-5); A.malloc('F0',S,-4); A.malloc('X',O-S,-3); A.malloc('P3',SEG-2*O,-2); A.free('X',-1)
def p_ohole2(A):
    # O hole elsewhere with F0 not in it; F0 in main
    A.malloc('P1',O,-5); A.malloc('X',O,-4); A.malloc('P3',SEG-2*O,-3); A.free('X',-2)
    A.malloc('F0',S,-1)
def p_main_after_pad(A):
    # main segment partially used at beginning by persistent block
    A.malloc('P1',3*S,-3); A.malloc('F0',S,-2)
def p_two_free_segments(A):
    A.new_segment(); A.new_segment(); A.malloc('F0',S,-1)
presets={'base':None,'isolated_low':p_isolated_low,'ohole':p_ohole,'ohole2':p_ohole2,'pad':p_main_after_pad,'twofree':p_two_free_segments}
def p_isolated_high(A):
    from alloc import SEG
    A.new_segment()          # seg0 = Y (free, lower address)
    x=A.new_segment()        # seg1 = X
    # fill X: P1 (2*O), F0, P2 (rest)
    seg=A.segs[1]
    from alloc import Block
    b=seg[0]
    def take(name,size):
        blk=seg[-1]
        if blk.size-size>0:
            nb=Block(1,blk.off+size,blk.size-size); blk.size=size; seg.append(nb)
        blk.alloc=True; blk.name=name; A.byname[name]=blk
    take('P1',2*O); take('F0',S); seg[-1].alloc=True; seg[-1].name='P2'; A.byname['P2']=seg[-1]
def p_isolated_low_exact(A):
    # X = [O1][O2][F0][O4] exact sizes, Y created on demand
    from alloc import SEG
    A.malloc('O1',O,-6); A.malloc('O2',O,-5); A.malloc('O3',O,-4); A.free('O3',-3); A.malloc('F0',S,-2); A.malloc('O4',O,-1)
presets['isolated_high']=p_isolated_high
presets['isolated_low_exact']=p_isolated_low_exact
