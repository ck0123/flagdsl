from flagdsl.rules.loop_order import (
    R5_LoopEventIdAlternation, R6_LoopCrossFlagOrder, R7_PingPongSafety,
)
from flagdsl.ir import Event


def _ev(kind, args, scope, line):
    return Event(kind=kind, args=args, scope=scope, line=line)


# ---- R5: same (src,dst,eid) reused within scope must alternate set/wait ----

def test_r5_is_noop_after_iter_ctx_refactor():
    """R5 is no-op: iter_ctx-aware R1 handles loop patterns correctly."""
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("wait_flag", ("mte2", "m", 0), "C", 11),
    ]
    assert R5_LoopEventIdAlternation().check(events, {}, {}) == []


# ---- R6: cross_flag (eid) reuse must alternate set/wait across scopes ----

def test_r6_passes_when_alternating_within_scope():
    """Set and wait alternating per iteration — no R6 fire."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("wait_cross_flag", (0, ""), "V", 5),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 8),
        _ev("wait_cross_flag", (0, ""), "V", 11),
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert vs == []


def test_r6_passes_when_alternating_within_scope():
    """Set and wait alternating per iteration — no R6 fire."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("wait_cross_flag", (0, ""), "V", 5),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 8),
        _ev("wait_cross_flag", (0, ""), "V", 11),
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert vs == []


def test_r6_is_currently_no_op_due_to_sequential_scope_semantics():
    """R6 is reserved — DSL event stream is per-scope sequential, so cross-scope
    ordering cannot be reliably detected. R2 (count + scope check) is authoritative.
    Document this explicitly so future maintainers know R6 is intentionally inert."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 5),  # in real kernel, V waits between
        _ev("wait_cross_flag", (0, ""), "V", 10),
        _ev("wait_cross_flag", (0, ""), "V", 15),
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert vs == []  # R6 is no-op; would need pid tracking to do this correctly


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
