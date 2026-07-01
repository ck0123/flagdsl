from flagdsl.rules.style import R11_ExcessiveBarrier, R13_ScopeNesting
from flagdsl.ir import Event


def _ev(kind, args, scope, line):
    return Event(kind=kind, args=args, scope=scope, line=line)


def test_r11_warns_on_three_consecutive_barriers():
    events = [
        _ev("barrier_all", None, "C", 10),
        _ev("barrier_all", None, "C", 11),
        _ev("barrier_all", None, "C", 12),
    ]
    vs = R11_ExcessiveBarrier().check(events, {}, {})
    assert any(v.rule_id == "R11" for v in vs)


def test_r11_passes_on_two_barriers():
    events = [
        _ev("barrier_all", None, "C", 10),
        _ev("barrier_all", None, "C", 11),
    ]
    assert R11_ExcessiveBarrier().check(events, {}, {}) == []


def test_r11_resets_across_other_events():
    events = [
        _ev("barrier_all", None, "C", 10),
        _ev("set_flag", ("mte2", "m", 0), "C", 11),
        _ev("barrier_all", None, "C", 12),
        _ev("barrier_all", None, "C", 13),
    ]
    assert R11_ExcessiveBarrier().check(events, {}, {}) == []


def test_r13_fails_on_nested_same_scope():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("enter_scope", "C", "C", 2),  # nested C in C
        _ev("exit_scope", "C", "C", 3),
        _ev("exit_scope", "C", "K", 4),
    ]
    vs = R13_ScopeNesting().check(events, {}, {})
    assert any(v.rule_id == "R13" for v in vs)


def test_r13_passes_on_distinct_nested_scopes():
    """Sanity: nested C → V is fine."""
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("enter_scope", "V", "C", 2),
        _ev("exit_scope", "V", "C", 3),
        _ev("exit_scope", "C", "K", 4),
    ]
    vs = R13_ScopeNesting().check(events, {}, {})
    assert vs == []
