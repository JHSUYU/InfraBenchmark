HIDDEN = (128, 640, 256, 896, 192, 448)
in_dim, dim, out_dim = 160, 320, 48
params = [("in_proj.weight", dim*in_dim), ("in_proj.bias", dim)]
for k, h in enumerate(HIDDEN):
    params += [(f"blocks.{k}.gamma", dim), (f"blocks.{k}.fc1.weight", h*dim), (f"blocks.{k}.fc1.bias", h),
               (f"blocks.{k}.fc2.weight", dim*h), (f"blocks.{k}.fc2.bias", dim)]
params += [("head.weight", out_dim*dim), ("head.bias", out_dim)]
total = sum(n for _, n in params)
ws = 4
psize = total / ws
print("n params", len(params), "total", total, "psize", psize)
off = 0
layout = {}
for name, n in params:
    s, e = off, off + n
    parts = [p for p in range(ws) if s < (p+1)*psize and e > p*psize]
    layout[name] = (s, e, parts)
    print(f"{name:22s} n={n:7d} [{s:8d},{e:8d}) partitions={parts}" + ("  EXTRA-LARGE" if n > 150000 else ""))
    off = e
