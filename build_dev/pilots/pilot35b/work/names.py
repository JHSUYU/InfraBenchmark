def names():
    n=['out_bias','ln_f.weight','ln_f.bias']
    for k in [5,4,3,2,1,0]:
        b=f'blocks.{k}.'
        n+= [b+'fc2.weight',b+'fc2.bias',b+'fc1.weight',b+'fc1.bias',b+'ln2.weight',b+'ln2.bias',
             b+'attn.in_proj_weight',b+'attn.in_proj_bias',b+'attn.out_proj.weight',b+'attn.out_proj.bias']
        if k>0: n.append(b+'sink')
        n+=[b+'ln1.weight',b+'ln1.bias']
    n+=['pos','tok.weight']
    assert len(n)==82
    return n
