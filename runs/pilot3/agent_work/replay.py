# Element-segment replay of buffer accesses, using the validated bucket model + trace times.
import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot3/work')
from model import simulate, trace_tokens, numel, order, partitions_of, in_partition

def build_ops(rank, step):
    """Return list of memory ops: dict(kind, mem, lo, hi, st, en, stream, seq, bucket, param)"""
    mt, buckets = simulate(rank)
    tt, _ = trace_tokens(rank, step)
    assert [x for x, _ in tt] == mt
    ops = []
    # walk model again in lockstep to attach meaning
    ti = 0
    # sequence of buckets in token order: each bucket begins with 'T' token
    # C7 tokens belong to param in hook order (non-xl), assign buffer/offset from bucket info
    c7_params = []
    for bi, b in enumerate(buckets):
        for p in b["params"]:
            if numel[p] <= 150000:
                c7_params.append((bi, p))
    c7i = 0
    bi = -1
    pending_calls = None
    for tok, rec in tt:
        if tok == "C7":
            bidx, p = c7_params[c7i]; c7i += 1
            b = buckets[bidx]
            ops.append(dict(kind="W", mem=f"buf{b['buf']}", lo=b["offs"][p], hi=b["offs"][p]+numel[p],
                            st=rec['t_start_us'], en=rec['t_end_us'], stream=7, seq=rec['seq'], bucket=bidx, param=p))
        elif tok == "T":
            bi += 1
            b = buckets[bi]
            call_iter = iter(b["calls"])
            cur_call = None
            cp_queue = []
        elif tok == "div":
            mem = f"buf{b['buf']}" if not b["xl"] else "xl:" + b["params"][0]
            ops.append(dict(kind="RMW", mem=mem, lo=0, hi=b["size"], st=rec['t_start_us'], en=rec['t_end_us'],
                            stream=20, seq=rec['seq'], bucket=bi, param=None))
        elif tok == "cat":
            cur_call = next(call_iter)
            mem = f"buf{b['buf']}" if not b["xl"] else "xl:" + b["params"][0]
            lo = cur_call[0][1]; hi = cur_call[-1][1] + cur_call[-1][2]
            ops.append(dict(kind="READ", mem=mem, lo=lo, hi=hi, st=rec['t_start_us'], en=rec['t_end_us'],
                            stream=20, seq=rec['seq'], bucket=bi, param=None))
            cur_call_has_cat = True
        elif tok == "AR":
            if cur_call is None or not cur_call_has_cat:
                cur_call = next(call_iter); cur_call_has_cat = False
                mem = f"buf{b['buf']}" if not b["xl"] else "xl:" + b["params"][0]
                lo = cur_call[0][1]; hi = cur_call[-1][1] + cur_call[-1][2]
                ops.append(dict(kind="AR_INPLACE", mem=mem, lo=lo, hi=hi, st=rec['t_start_us'], en=rec['t_end_us'],
                                stream=16, seq=rec['seq'], bucket=bi, param=None))
            else:
                ops.append(dict(kind="AR_SEP", mem="cat", lo=0, hi=0, st=rec['t_start_us'], en=rec['t_end_us'],
                                stream=16, seq=rec['seq'], bucket=bi, param=None))
            cp_queue = [s for s in cur_call if s[0] == rank and cur_call_has_cat]
            cur_call = None; cur_call_has_cat = False
        elif tok == "cp20":
            if cp_queue:
                dst, bo, n = cp_queue.pop(0)
                mem = f"buf{b['buf']}" if not b["xl"] else "xl:" + b["params"][0]
                ops.append(dict(kind="W_AR", mem=mem, lo=bo, hi=bo+n, st=rec['t_start_us'], en=rec['t_end_us'],
                                stream=20, seq=rec['seq'], bucket=bi, param=None))
            else:
                ops.append(dict(kind="GIP_COPY", mem="gip", lo=0, hi=0, st=rec['t_start_us'], en=rec['t_end_us'],
                                stream=20, seq=rec['seq'], bucket=bi, param=None))
        elif tok == "empty20":
            pass
    # xl params: grad produced on s7 before trigger; model as write at time of producing kernel unknown,
    # but stream-ordered before the trigger; represent as W with st=en=-1 (before everything)
    for bidx, b in enumerate(buckets):
        if b["xl"]:
            p = b["params"][0]
            ops.append(dict(kind="W", mem="xl:"+p, lo=0, hi=numel[p], st=-1, en=-1, stream=7, seq=-1, bucket=bidx, param=p))
    return ops, buckets

MODIFY = {"W", "RMW", "AR_INPLACE", "W_AR"}

def before(x, y):
    """definitely x finished before y started"""
    if x["stream"] == y["stream"]:
        return x["seq"] < y["seq"]
    return x["en"] <= y["st"]

def classify(rank, step, verbose=False):
    ops, buckets = build_ops(rank, step)
    result = {}
    details = {}
    for bidx, b in enumerate(buckets):
        mem = f"buf{b['buf']}" if not b["xl"] else "xl:" + b["params"][0]
        div = [o for o in ops if o["bucket"] == bidx and o["kind"] == "RMW"][0]
        reads = [o for o in ops if o["bucket"] == bidx and o["kind"] in ("READ", "AR_INPLACE")]
        for p in b["params"]:
            lo0 = 0 if b["xl"] else b["offs"][p]
            hi0 = lo0 + numel[p]
            c = [o for o in ops if o["kind"] == "W" and o["param"] == p][0]
            # breakpoints
            others = [o for o in ops if o["mem"] == mem and o["kind"] in MODIFY and o is not c and o is not div
                      and not (o["bucket"] == bidx and o["kind"] == "AR_INPLACE")
                      and o["hi"] > lo0 and o["lo"] < hi0]
            # read op(s) covering each element
            pts = {lo0, hi0}
            for o in others + reads:
                pts.add(max(lo0, min(hi0, o["lo"]))); pts.add(max(lo0, min(hi0, o["hi"])))
            pts = sorted(pts)
            segs = []
            for a, z in zip(pts, pts[1:]):
                if a == z: continue
                rd = [r for r in reads if r["lo"] <= a and r["hi"] >= z]
                assert len(rd) == 1, (p, a, z, rd)
                r = rd[0]
                st = "intact"; why = []
                for o in others:
                    if not (o["lo"] <= a and o["hi"] >= z):
                        assert o["hi"] <= a or o["lo"] >= z
                        continue
                    # is o between c and r ?
                    if before(o, c) or before(r, o):
                        # o entirely before the copy, or after the read: harmless
                        # (except an in-place AR of the SAME read? not in others)
                        continue
                    if before(c, o) and before(o, r):
                        st = "corrupted"; why.append(("definitely-between", o["kind"], o["seq"], o["bucket"]))
                    else:
                        if st != "corrupted": st = "unknown"
                        why.append(("overlap", o["kind"], o["seq"], o["bucket"]))
                segs.append((a - lo0, z - lo0, st, why))
            sts = [s[2] for s in segs]
            res = "corrupted" if "corrupted" in sts else ("unknown" if "unknown" in sts else "intact")
            result[p] = res
            details[p] = (bidx, mem, lo0, c["seq"], div["seq"], [r["seq"] for r in reads], segs)
    return result, details, buckets

if __name__ == "__main__":
    rank = int(sys.argv[1]); step = int(sys.argv[2])
    res, det, buckets = classify(rank, step)
    letters = "ABCDEFGHIJKLMNOP"
    for p in order:
        bidx, mem, lo0, cseq, dseq, rseqs, segs = det[p]
        print(f"{p:22s} {res[p]:9s} bucket {letters[bidx]} {mem:24s} off={lo0:6d} copy_seq={cseq} div_seq={dseq} read_seq={rseqs}")
        if res[p] != "intact":
            for a, z, st, why in segs:
                if st != "intact":
                    print(f"      elems [{a},{z}) {st}: {why}")
