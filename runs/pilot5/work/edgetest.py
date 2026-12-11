import sys
sys.path.insert(0, '.')
import hb
from variants import answers
from layout import push_order
base = answers(push_order())
orig = hb.HB.rel
def rel2(self, a, b):
    r = orig(self, a, b)
    if r == 'unknown':
        if a['t_end_us'] <= b['t_start_us']: return 'before'
        if b['t_end_us'] <= a['t_start_us']: return 'after'
    return r
hb.HB.rel = rel2
alt = answers(push_order())
for q in base:
    if str(base[q]) != str(alt[q]): print('EDGE-SENSITIVE', q, base[q], alt[q])
print('checked')
