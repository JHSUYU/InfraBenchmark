import json
from parse import load

class HB:
    """happens-before info for one rank file"""
    def __init__(self, r):
        recs = load(r)
        self.recs = recs
        front = {}      # stream -> dict(stream -> max op idx known complete before next op on this stream)
        last = {}       # stream -> last op idx issued
        evs = {}
        self.info = {}  # seq -> (stream, idx, pre dict)
        def mx(a, b):
            c = dict(a)
            for k, v in b.items():
                if c.get(k, -1) < v: c[k] = v
            return c
        for d in recs:
            t = d['type']
            if t == 'op':
                s = d['stream']
                i = last.get(s, -1) + 1
                last[s] = i
                pre = dict(front.get(s, {}))
                pre[s] = i - 1
                self.info[d['seq']] = (s, i, pre)
                f = dict(front.get(s, {})); f[s] = i
                front[s] = f
            elif t == 'event_record':
                s = d['stream']
                f = dict(front.get(s, {}))
                if s in last: f[s] = last[s]
                evs[d['event']] = f
            elif t == 'event_wait':
                s = d['stream']
                if d['event'] in evs:
                    front[s] = mx(front.get(s, {}), evs[d['event']])
                else:
                    pass  # record cut off
            elif t in ('sync_device', 'sync_stream', 'sync_event'):
                if t == 'sync_device':
                    cov = dict(last)
                elif t == 'sync_stream':
                    s = d['stream']
                    cov = dict(front.get(s, {}))
                    if s in last: cov[s] = last[s]
                else:
                    cov = evs.get(d['event'], {})
                for s in set(list(front.keys()) + list(last.keys())):
                    front[s] = mx(front.get(s, {}), cov)
                # streams created later also inherit: store a global floor
                self._floor = mx(getattr(self, '_floor', {}), cov)
        # note: streams are all known early, fine

    def hb(self, a, b):
        """op a (record) happens-before op b (forced)"""
        sa, ia, _ = self.info[a['seq']]
        sb, ib, preb = self.info[b['seq']]
        if sa == sb:
            return ia < ib
        return preb.get(sa, -1) >= ia

    def rel(self, a, b):
        """'before' if a definitely completes before b starts, 'after' if b before a, else 'unknown'"""
        f1 = self.hb(a, b); f2 = self.hb(b, a)
        assert not (f1 and f2)
        t1 = a['t_end_us'] < b['t_start_us']
        t2 = b['t_end_us'] < a['t_start_us']
        if f1:
            assert not t2, (a, b)
            return 'before'
        if f2:
            assert not t1, (a, b)
            return 'after'
        if t1: return 'before'
        if t2: return 'after'
        return 'unknown'
