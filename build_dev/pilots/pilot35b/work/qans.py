import json, sys
import analyze as AN
from parse import load, pushes
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot35b/app/questions.json'))
def answers(preset=None, verbose=True):
    for r in range(4):
        if r not in AN.pushes_cache: AN.pushes_cache[r]=pushes(load(r))
    res={r:AN.analyze(r,preset) for r in range(4)}
    out={'local':[], 'applied':[]}
    for e in Q['local_gradient']:
        key=(e['step'],e['tensor'])
        v=res[e['rank']].get(key,('correct(not packed)',None))
        out['local'].append((e['rank'],e['step'],e['tensor'],v[0]))
        if verbose: print('L',e['rank'],e['step'],e['tensor'],v[0],v[1])
    for e in Q['applied']:
        key=(e['step'],e['tensor'])
        vs=[res[r][key][0] for r in range(4)]
        out['applied'].append((e['step'],e['tensor'],vs))
        if verbose: print('A',e['step'],e['tensor'],vs)
    return out,res
if __name__=='__main__':
    answers()
