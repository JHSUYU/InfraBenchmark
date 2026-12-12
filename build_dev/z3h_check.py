"""Version 11: tracer/grad_copy_z3.gradient_reads on a recording: per rank and step the large gradients (copied or
not, label at 50 us, read delay) and, for the validate run, against the real numbers.  usage: z3h_check.py RUN"""
import collections, json, os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tracer")); sys.path.insert(0, os.path.join(ROOT, "repro", "z3"))
from grad_copy_z3 import gradient_reads, large_names  # noqa: E402
from model import TinyLM  # noqa: E402
m = TinyLM(hidden=(int(sys.argv[2]),) * 6) if len(sys.argv) > 2 and sys.argv[2] != "-" else TinyLM(); names = [n for n, _ in m.named_parameters()]; sizes = {n: p.numel() for n, p in m.named_parameters()}
run = sys.argv[1]
def short(p): return p.replace("blocks.", "b").replace(".weight", "").replace("attn.in_proj_", "ip")
for kind in (sys.argv[3].split(",") if len(sys.argv) > 3 else ("bug_traced", "bug_validate")):
    print("#####", kind); tot = collections.Counter(); conf = collections.Counter()
    for rank in range(4):
        recs = json.load(open(os.path.join(run, kind, "trace", f"rank{rank}.trace.json")))["records"]
        g = gradient_reads(recs, names, sizes)
        print(f"== rank {rank}")
        for s in sorted({k[0] for k in g}):
            row = []
            for p in large_names(names):
                e = g[(s, p)]; r = e["read"]; d = (r["t_start_us"] - r["t_submit_us"]) / 1000
                lab = e["labels"][50.0]
                row.append(f"{short(p)}:{'' if e['copied'] else 'n'}{lab[0].upper()}{d:.0f}")
                tot[(e["copied"], d >= 1, lab)] += 1
            print(f"  s{s}: " + " ".join(row))
        if kind == "bug_validate":
            v = torch.load(os.path.join(run, kind, "validate", f"rank{rank}.pt"))
            for s, (loc, buc) in enumerate(zip(v["local"], v["bucket"])):
                for p in large_names(names):
                    real = "correct" if torch.equal(loc[p], buc[p]) else "wrong"
                    lab = g[(s, p)]["labels"][50.0]
                    conf[(g[(s, p)]["copied"], lab, real)] += 1
                    if lab != real and lab != "unknown":
                        print("   MISMATCH", rank, s, p, lab, real)
    print("copied/delayed/label:", dict(tot))
    if conf:
        print("validate (copied, label, real):", dict(conf))
