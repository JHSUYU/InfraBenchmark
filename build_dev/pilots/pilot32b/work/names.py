def push_names():
    names=['out_bias','ln_f.weight','ln_f.bias']
    for b in range(5,-1,-1):
        p=f'blocks.{b}.'
        names += [p+'fc2.weight',p+'fc2.bias',p+'fc1.weight',p+'fc1.bias',p+'ln2.weight',p+'ln2.bias',
                  p+'attn.in_proj_weight',p+'attn.in_proj_bias',p+'attn.out_proj.weight',p+'attn.out_proj.bias']
        if b>0: names.append(p+'sink')
        names += [p+'ln1.weight',p+'ln1.bias']
    names += ['pos','tok.weight']
    return names
