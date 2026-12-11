import json
from evalr2 import *
Q=json.load(open('../app/questions.json'))
for model in ('a','b'):
    print('MODEL',model)
    for q in Q['handed_over']:
        if q['step']<2: print('  H',q,'not_recorded'); continue
        (v,runs),ci=q_handed(q['rank'],q['step'],q['tensor'],model)
        print('  H',q['rank'],q['step'],q['tensor'],'chunk',NAMES[ci],v,runs[:6])
    for q in Q['applied']:
        if q['step']<2: print('  A',q,'not_recorded'); continue
        (v,runs),ci=q_applied(q['step'],q['tensor'],model)
        print('  A',q['step'],q['tensor'],'chunk',NAMES[ci],v,runs[:6])
