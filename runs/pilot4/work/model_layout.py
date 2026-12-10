"""Parameter layout, ownership and bucket simulation for TinyLM under fleetrain shard stage 1."""

WORLD = 4
CHUNK = 262144


def params_in_order():
    # model.named_parameters() order: root params first (pos, out_bias), then tok, blocks, ln_f
    ps = [("pos", 32 * 256), ("out_bias", 4096), ("tok.weight", 4096 * 256)]
    for b in range(6):
        p = f"blocks.{b}."
        ps += [
            (p + "ln1.weight", 256), (p + "ln1.bias", 256),
            (p + "attn.in_proj_weight", 768 * 256), (p + "attn.in_proj_bias", 768),
            (p + "attn.out_proj.weight", 256 * 256), (p + "attn.out_proj.bias", 256),
            (p + "ln2.weight", 256), (p + "ln2.bias", 256),
            (p + "fc1.weight", 1024 * 256), (p + "fc1.bias", 1024),
            (p + "fc2.weight", 256 * 1024), (p + "fc2.bias", 256),
        ]
    ps += [("ln_f.weight", 256), ("ln_f.bias", 256)]
    return ps


PARAMS = params_in_order()
SIZE = dict(PARAMS)
TOTAL = sum(n for _, n in PARAMS)
assert TOTAL == 5799936 and len(PARAMS) == 77
ALIGN = 2 * WORLD
FLAT = ((TOTAL + ALIGN - 1) // ALIGN) * ALIGN
PART = FLAT // WORLD
FLAT_OFF = {}
o = 0
for name, n in PARAMS:
    FLAT_OFF[name] = o
    o += n


def owners(name):
    """list of (rank, offset_within_param, numel) pieces, sorted by offset."""
    s, n = FLAT_OFF[name], SIZE[name]
    res = []
    for r in range(WORLD):
        a, b = max(s, r * PART), min(s + n, (r + 1) * PART)
        if a < b:
            res.append((r, a - s, b - a))
    return res


def hook_order(ln_wb=("weight", "bias")):
    order = ["out_bias"] + [f"ln_f.{x}" for x in ln_wb]
    for b in range(5, -1, -1):
        p = f"blocks.{b}."
        order += [p + "fc2.bias", p + "fc2.weight", p + "fc1.bias", p + "fc1.weight"]
        order += [p + f"ln2.{x}" for x in ln_wb]
        order += [p + "attn.out_proj.bias", p + "attn.out_proj.weight", p + "attn.in_proj_bias",
                  p + "attn.in_proj_weight"]
        order += [p + f"ln1.{x}" for x in ln_wb]
    order += ["pos", "tok.weight"]
    assert sorted(order) == sorted(SIZE)
    return order


def buckets(order):
    """Simulate push_grad_to_queue / flush_grad_queue.

    Returns list of flushes: dict(slot, params=[(name, off_in_slot, numel)], oversize=bool)."""
    flushes = []
    slot = 0
    cur = []
    numel = 0
    oversize = None
    for name in order:
        n = SIZE[name]
        if numel + n > CHUNK:
            flushes.append(dict(slot=slot, params=cur, oversize=oversize))
            slot = 1 - slot
            cur, numel, oversize = [], 0, None
        if n > CHUNK:
            oversize = name
            cur.append((name, None, n))
        else:
            cur.append((name, numel, n))
        numel += n
    flushes.append(dict(slot=slot if oversize is None else None, params=cur, oversize=oversize))
    # spans (as in sync_flat_grads): per param, owners sorted by offset; merge consecutive same rank
    for f in flushes:
        spans = []  # [rank, bucket_off, numel, [(param, param_off, n, bucket_off)]]
        cur_off = 0
        prev = None
        for name, off, n in f["params"]:
            for r, poff, pn in owners(name):
                if prev == r:
                    spans[-1][2] += pn
                    spans[-1][3].append((name, poff, pn, cur_off))
                else:
                    spans.append([r, cur_off, pn, [(name, poff, pn, cur_off)]])
                cur_off += pn
                prev = r
        f["spans"] = spans
        f["cat"] = len(spans) > 1
    return flushes


if __name__ == "__main__":
    print("FLAT", FLAT, "PART", PART)
    for name, n in PARAMS:
        print(f"{name:28s} {n:8d} off {FLAT_OFF[name]:8d} owners {owners(name)}")
    fl = buckets(hook_order())
    for i, f in enumerate(fl):
        print(i, "slot", f["slot"], "cat", f["cat"], "spans", [(s[0], s[1], s[2]) for s in f["spans"]])
        for p in f["params"]:
            print("     ", p)
