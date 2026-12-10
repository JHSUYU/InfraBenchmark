"""Unit tests for the checker on tiny HAND-WRITTEN (synthetic) record lists.

These are not GPU traces; they only test the happens-before logic.
Run: python tracer/test_check.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check import describe, find_pairs


def build(items):
    recs = []
    for seq, it in enumerate(items):
        r = dict(it)
        r["seq"] = seq
        if r["type"] == "op":
            r.setdefault("reads", [])
            r.setdefault("writes", [])
            r.setdefault("t_start_us", seq)
            r.setdefault("t_end_us", seq + 0.5)
        recs.append(r)
    return recs


def op(stream, reads=(), writes=(), **kw):
    return dict(type="op", stream=stream, reads=[list(x) for x in reads], writes=[list(x) for x in writes], **kw)


W = [(0, 0, 100)]  # buffer 0, bytes 0..100

CASES = {
    "two writers, different streams, nothing between": ([op(1, writes=W), op(2, writes=W)], 1),
    "same stream": ([op(1, writes=W), op(1, writes=W)], 0),
    "two readers": ([op(1, reads=W), op(2, reads=W)], 0),
    "read then write, unordered": ([op(1, reads=W), op(2, writes=W)], 1),
    "different buffers": ([op(1, writes=[(0, 0, 100)]), op(2, writes=[(1, 0, 100)])], 0),
    "same buffer, disjoint ranges": ([op(1, writes=[(0, 0, 50)]), op(2, writes=[(0, 50, 50)])], 0),
    "event record on 1 then wait on 2": ([
        op(1, writes=W),
        dict(type="event_record", event=7, stream=1),
        dict(type="event_wait", event=7, stream=2),
        op(2, writes=W)
    ], 0),
    "event recorded BEFORE the first op does not cover it": ([
        dict(type="event_record", event=7, stream=1),
        op(1, writes=W),
        dict(type="event_wait", event=7, stream=2),
        op(2, writes=W)
    ], 1),
    "wait in the wrong direction only": ([
        dict(type="event_record", event=7, stream=2),
        dict(type="event_wait", event=7, stream=1),
        op(1, writes=W),
        op(2, writes=W)
    ], 1),
    "chain through a third stream": ([
        op(1, writes=W),
        dict(type="event_record", event=1, stream=1),
        dict(type="event_wait", event=1, stream=3),
        op(3),
        dict(type="event_record", event=2, stream=3),
        dict(type="event_wait", event=2, stream=2),
        op(2, writes=W)
    ], 0),
    "host waits for the device in between": ([op(1, writes=W), dict(type="sync_device"),
                                             op(2, writes=W)], 0),
    "host waits for the other stream only": ([op(1, writes=W),
                                              dict(type="sync_stream", stream=3),
                                              op(2, writes=W)], 1),
    "host waits for the right stream": ([op(1, writes=W),
                                         dict(type="sync_stream", stream=1),
                                         op(2, writes=W)], 0),
    "host waits for an event": ([
        op(1, writes=W),
        dict(type="event_record", event=5, stream=1),
        dict(type="sync_event", event=5),
        op(2, writes=W)
    ], 0),
    "buffer reused in turn (the shape of the bug)": ([
        op(1, writes=W),  # fill buffer on compute stream
        dict(type="event_record", event=1, stream=1),
        dict(type="event_wait", event=1, stream=2),
        op(2, writes=W),  # reduce on other stream
        op(1, writes=W),  # refill on compute stream without waiting
    ], 1),
    "same, but compute stream waits first": ([
        op(1, writes=W),
        dict(type="event_record", event=1, stream=1),
        dict(type="event_wait", event=1, stream=2),
        op(2, writes=W),
        dict(type="event_record", event=2, stream=2),
        dict(type="event_wait", event=2, stream=1),
        op(1, writes=W),
    ], 0),
}


def main():
    bad = 0
    for name, (items, want) in CASES.items():
        got = len(find_pairs(build(items)))
        ok = got == want
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: pairs={got} expected={want}")
    # manifested flag
    recs = build([op(1, writes=W, t_start_us=10, t_end_us=20), op(2, writes=W, t_start_us=15, t_end_us=16)])
    d = describe(find_pairs(recs))
    ok = d[0]["manifested"] is True
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} manifested when the later-submitted op starts before the earlier one ends")
    recs = build([op(1, writes=W, t_start_us=10, t_end_us=20), op(2, writes=W, t_start_us=25, t_end_us=26)])
    d = describe(find_pairs(recs))
    ok = d[0]["manifested"] is False
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} not manifested when it starts after the earlier one ended")
    print("ALL PASSED" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
