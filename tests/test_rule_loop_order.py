from flagdsl.rules.loop_order import (
    R5_LoopEventIdAlternation, R6_LoopCrossFlagOrder, R7_PingPongSafety,
)
from flagdsl.ir import Event


def _ev(kind, args, scope, line):
    return Event(kind=kind, args=args, scope=scope, line=line)


# ---- R5: same (src,dst,eid) reused within scope must alternate set/wait ----

def test_r5_passes_strict_alternation():
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("wait_flag", ("mte2", "m", 0), "C", 11),
        _ev("set_flag", ("mte2", "m", 0), "C", 12),
        _ev("wait_flag", ("mte2", "m", 0), "C", 13),
    ]
    assert R5_LoopEventIdAlternation().check(events, {}, {}) == []


def test_r5_warns_on_consecutive_sets():
    """R5 is WARN not ERROR — ping-pong prefetch is a legal pattern."""
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("set_flag", ("mte2", "m", 0), "C", 11),  # consecutive
        _ev("wait_flag", ("mte2", "m", 0), "C", 12),
    ]
    vs = R5_LoopEventIdAlternation().check(events, {}, {})
    r5 = [v for v in vs if v.rule_id == "R5"]
    assert len(r5) >= 1
    assert r5[0].severity.name == "WARN"


def test_r5_single_use_does_not_trigger():
    """Single set/wait pair in a scope (not loop) — R5 does not fire."""
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("wait_flag", ("mte2", "m", 0), "C", 11),
    ]
    assert R5_LoopEventIdAlternation().check(events, {}, {}) == []


# ---- R6: cross_flag (eid) reuse must alternate set/wait across scopes ----

def test_r6_passes_cross_scope_loop_pair():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("exit_scope", "C", "K", 3),
        _ev("enter_scope", "V", "K", 4),
        _ev("wait_cross_flag", (0, ""), "V", 5),
        _ev("exit_scope", "V", "K", 6),
        # second iteration
        _ev("enter_scope", "C", "K", 7),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 8),
        _ev("exit_scope", "C", "K", 9),
        _ev("enter_scope", "V", "K", 10),
        _ev("wait_cross_flag", (0, ""), "V", 11),
        _ev("exit_scope", "V", "K", 12),
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert vs == []


def test_r6_fails_on_consecutive_sets_without_wait():
    """Two set_cross_flag in a row, no wait between — bug."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 5),
        _ev("wait_cross_flag", (0, ""), "V", 10),
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert any(v.rule_id == "R6" for v in vs)


def test_r6_fails_on_consecutive_waits_without_set():
    """Two wait_cross_flag in a row, no set between — bug."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("wait_cross_flag", (0, ""), "V", 5),
        _ev("wait_cross_flag", (0, ""), "V", 8),
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert any(v.rule_id == "R6" for v in vs)


def test_r6_single_pair_does_not_trigger():
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 1),
        _ev("wait_cross_flag", (0, ""), "V", 5),
    ]
    assert R6_LoopCrossFlagOrder().check(events, {}, {}) == []


# ---- R7: ping-pong heuristic (INFO-only, very loose) ----

def test_r7_does_not_crash_on_simple_alternation():
    """R7 is heuristic — must not produce ERROR on legal ping-pong."""
    events = [
        _ev("set_flag", ("mte2", "v", 2), "V", 10),
        _ev("wait_flag", ("mte2", "v", 2), "V", 11),
        _ev("set_flag", ("mte2", "v", 3), "V", 12),
        _ev("wait_flag", ("mte2", "v", 3), "V", 13),
    ]
    vs = R7_PingPongSafety().check(events, {}, {})
    # R7 is INFO-only; even if it fires, severity must be < WARN
    for v in vs:
        assert v.severity.name == "INFO"
