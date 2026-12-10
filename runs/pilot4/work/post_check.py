import re
for line in open("analysis_wb.txt"):
    m = re.search(r"post write (\S+) \(([\d.]+), ([\d.]+)\) vs res \(([\d.]+), ([\d.]+)\) keep \(([\d.]+), ([\d.]+)\)", line)
    if not m: continue
    ws, we, rs, re_, ks, ke = map(float, m.groups()[1:])
    over_res = not (we < rs or ws > re_)
    over_keep = not (we < ks or ws > ke)
    if not over_res or over_keep:
        print(line.strip(), over_res, over_keep)
