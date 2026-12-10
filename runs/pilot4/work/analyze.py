"""Race analysis of the double-buffered gradient queue (grad_queue_buffers) per rank and step."""
import json
import sys
from model_layout import SIZE, WORLD, owners, hook_order, buckets
from parse_trace import load, split_steps, backward_structure

LN_ORDER = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 and "," in sys.argv[1] else ("weight", "bias")
ORDER = hook_order(LN_ORDER)
FLUSHES = buckets(ORDER)
NB = len(FLUSHES)


def iv(op):
    return (op["t_start_us"], op["t_end_us"])


def rel(a, b):
    """order of interval a relative to b by times: 'before', 'after', 'overlap'"""
    if a[1] < b[0]:
        return "before"
    if a[0] > b[1]:
        return "after"
    return "overlap"


def overlap(a0, a1, b0, b1):
    lo, hi = max(a0, b0), min(a1, b1)
    return (lo, hi) if lo < hi else None


def build(rank, step, seg):
    items, _ = backward_structure(seg)
    copies = [x for t, x in items if t == "copy"]
    fls = [x for t, x in items if t == "flush"]
    assert len(copies) == 76 and len(fls) == NB
    # assign copies to (bucket, param)
    ci = 0
    W = []  # per bucket: list of (param, off, n, op)
    for k, f in enumerate(FLUSHES):
        lst = []
        for name, off, n in f["params"]:
            if off is None:
                continue
            lst.append((name, off, n, copies[ci]))
            ci += 1
        W.append(lst)
    assert ci == 76
    # comm ops per bucket
    C = []
    for k, f in enumerate(FLUSHES):
        fl = fls[k]
        pre = fl["pre"]
        names = [o["name"] for o in pre]
        assert names[0] == "aten::div_", names
        div = pre[0]
        cat = None
        if f["cat"]:
            assert names == ["aten::div_", "aten::cat"], names
            cat = pre[1]
        else:
            assert names == ["aten::div_"], names
        ar = fl["ar"]
        post = [o for o in fl["post"] if o["name"] == "aten::copy_"]
        # expected copy-backs and keeps for this rank
        cbs = []
        if f["cat"]:
            for sp in f["spans"]:
                if sp[0] == rank:
                    cbs.append((sp[1], sp[2]))
        keeps = []
        for name, off, n in f["params"]:
            if any(r == rank for r, _, _ in owners(name)):
                keeps.append((name, off, n))
        assert len(post) == len(cbs) + len(keeps), (rank, step, k, len(post), cbs, keeps)
        cb_ops = list(zip(cbs, post[:len(cbs)]))
        keep_ops = list(zip(keeps, post[len(cbs):]))
        C.append(dict(div=div, cat=cat, ar=ar, cb=cb_ops, keep=keep_ops, numel=sum(n for _, _, n in f["params"])))
    return W, C


def worst(a, b):
    rank_ = {"fine": 0, "amb": 1, "bad": 2}
    return a if rank_[a] >= rank_[b] else b


def analyze_rank_step(rank, step, W, C):
    """Return dict (bucket k, param) -> contribution status, details; and post status for owned elements."""
    contrib = {}
    post = {}
    details = []
    for k, f in enumerate(FLUSHES):
        slot = f["slot"]
        if slot is None:
            # oversize param, reduced in place in its own grad tensor
            name = f["params"][0][0]
            contrib[name] = ("fine", [])
            post[name] = ("fine", [])
            continue
        Ck = C[k]
        read_iv = iv(Ck["cat"]) if Ck["cat"] is not None else iv(Ck["ar"])
        for (name, off, n, wop) in W[k]:
            st = "fine"
            why = []
            # (a) later writes into same slot overlapping this param's region
            for k2 in range(k + 1, NB):
                if FLUSHES[k2]["slot"] != slot:
                    continue
                for (n2, off2, nn2, wop2) in W[k2]:
                    ov = overlap(off, off + n, off2, off2 + nn2)
                    if not ov:
                        continue
                    r = rel(iv(wop2), read_iv)
                    if r == "before":
                        s = "bad"
                    elif r == "overlap":
                        s = "amb"
                    else:
                        s = "fine"
                    if s != "fine":
                        why.append((s, f"later write b{k2}:{n2} {iv(wop2)} vs read b{k} {read_iv}", ov))
                    st = worst(st, s)
            # (b) earlier comm-side modifying ops of same slot happening after this write
            for k0 in range(0, k):
                if FLUSHES[k0]["slot"] != slot:
                    continue
                C0 = C[k0]
                mods = [("div", iv(C0["div"]), (0, C0["numel"]))]
                if C0["cat"] is None:
                    mods.append(("ar", iv(C0["ar"]), (0, C0["numel"])))
                for (cboff, cbn), cbop in C0["cb"]:
                    mods.append(("cb", iv(cbop), (cboff, cboff + cbn)))
                for kind, miv, (a, b) in mods:
                    ov = overlap(off, off + n, a, b)
                    if not ov:
                        continue
                    r = rel(miv, iv(wop))
                    if r == "after":
                        s = "bad"
                    elif r == "overlap":
                        s = "amb"
                    else:
                        s = "fine"
                    if s != "fine":
                        why.append((s, f"earlier {kind} b{k0} {miv} vs write b{k}:{name} {iv(wop)}", ov))
                    st = worst(st, s)
            contrib[name] = (st, why)
            details.append((k, name, st, why))
        # (c) post-reduction on owner: for each keep of this rank in bucket k
        for (kname, koff, kn), kop in Ck["keep"]:
            # owned element range of param in slot coordinates
            st = "fine"
            why = []
            for r_, poff, pn in owners(kname):
                if r_ != rank:
                    continue
                lo, hi = koff + poff, koff + poff + pn
                # result write op(s) covering [lo,hi)
                if Ck["cat"] is None:
                    wres = [(iv(Ck["ar"]), (lo, hi))]
                else:
                    wres = []
                    for (cboff, cbn), cbop in Ck["cb"]:
                        ov = overlap(lo, hi, cboff, cboff + cbn)
                        if ov:
                            wres.append((iv(cbop), ov))
                    assert sum(b - a for _, (a, b) in wres) == hi - lo
                for wiv, (a, b) in wres:
                    for k2 in range(k + 1, NB):
                        if FLUSHES[k2]["slot"] != slot:
                            continue
                        for (n2, off2, nn2, wop2) in W[k2]:
                            ov = overlap(a, b, off2, off2 + nn2)
                            if not ov:
                                continue
                            r1 = rel(iv(wop2), wiv)
                            r2 = rel(iv(wop2), iv(kop))
                            if r1 == "after" and r2 == "before":
                                s = "bad"
                            elif r1 == "before" or r2 == "after":
                                s = "fine"
                            else:
                                s = "amb"
                            if s != "fine":
                                why.append((s, f"post write b{k2}:{n2} {iv(wop2)} vs res {wiv} keep {iv(kop)}", ov))
                            st = worst(st, s)
            post[kname] = (st, why)
    return contrib, post, details


def main():
    res = {}
    for r in range(WORLD):
        recs = load(r)
        steps = split_steps(recs)
        for s in sorted(steps):
            if s < 2:
                continue
            W, C = build(r, s, steps[s])
            contrib, post, details = analyze_rank_step(r, s, W, C)
            res[(r, s)] = (contrib, post)
    return res


if __name__ == "__main__":
    res = main()
    for (r, s), (contrib, post) in sorted(res.items()):
        bad = {p: v for p, v in contrib.items() if v[0] != "fine"}
        pb = {p: v for p, v in post.items() if v[0] != "fine"}
        print(f"rank {r} step {s}: contrib non-fine {len(bad)}, post non-fine {len(pb)}")
        for p, (st, why) in bad.items():
            print(f"   C {p:30s} {st}")
            for w in why:
                print("        ", w)
        for p, (st, why) in pb.items():
            print(f"   P {p:30s} {st}")
            for w in why:
                print("        ", w)
