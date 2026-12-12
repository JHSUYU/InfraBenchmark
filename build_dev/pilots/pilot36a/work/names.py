def push_names():
    names=['out_bias','ln_f.weight','ln_f.bias']
    for k in range(5,-1,-1):
        b=f'blocks.{k}.'
        names+= [b+'fc2.weight',b+'fc2.bias',b+'fc1.weight',b+'fc1.bias',b+'ln2.weight',b+'ln2.bias',
                 b+'attn.in_proj_weight',b+'attn.in_proj_bias',b+'attn.out_proj.weight',b+'attn.out_proj.bias']
        if k>0: names.append(b+'sink?')
        names+=[b+'ln1.weight?',b+'ln1.bias?']
    names+=['pos','tok.weight']
    assert len(names)==82
    return names
