from flagdsl.rules.literals import R3_PipeLiteral, R4_EventIdRange
from flagdsl.ir import Event


def _ev(kind, args, scope, line):
    return Event(kind=kind, args=args, scope=scope, line=line)


# ---- R3: pipe literal must be in valid set ----

def test_r3_passes_on_valid_pipes():
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 1),
        _ev("wait_flag", ("mte2", "m", 0), "C", 2),
    ]
    assert R3_PipeLiteral().check(events, {}, {}) == []


def test_r3_fails_on_typo():
    events = [_ev("set_flag", ("mt2", "m", 0), "C", 1)]  # mt2 typo
    vs = R3_PipeLiteral().check(events, {}, {})
    assert any(v.rule_id == "R3" for v in vs)
    assert "mte2" in vs[0].suggestion


def test_r3_fails_on_unknown_pipe():
    events = [_ev("set_flag", ("xxx", "m", 0), "C", 1)]
    vs = R3_PipeLiteral().check(events, {}, {})
    assert any(v.rule_id == "R3" for v in vs)


def test_r3_checks_cross_flag_pipe():
    events = [_ev("set_cross_flag", ("FOO", 0, 2), "C", 1)]
    vs = R3_PipeLiteral().check(events, {}, {})
    assert any(v.rule_id == "R3" for v in vs)


def test_r3_case_insensitive():
    """tilelang uppercases internally; MTE2 should be accepted as mte2."""
    events = [_ev("set_flag", ("MTE2", "M", 0), "C", 1)]
    vs = R3_PipeLiteral().check(events, {}, {})
    assert vs == []


# ---- R4: eventId range ----

def test_r4_passes_on_valid_eid():
    events = [_ev("set_flag", ("mte2", "m", 0), "C", 1)]
    assert R4_EventIdRange().check(events, {}, {}) == []


def test_r4_warns_on_oversized_eid():
    events = [_ev("set_flag", ("mte2", "m", 100), "C", 1)]
    vs = R4_EventIdRange().check(events, {}, {})
    assert any(v.rule_id == "R4" for v in vs)
    assert vs[0].severity.name == "WARN"


def test_r4_warns_on_negative_eid():
    events = [_ev("set_flag", ("mte2", "m", -1), "C", 1)]
    vs = R4_EventIdRange().check(events, {}, {})
    assert any(v.rule_id == "R4" for v in vs)


def test_r4_checks_cross_flag_eid():
    events = [_ev("set_cross_flag", ("FIX", 50, 2), "C", 1)]
    vs = R4_EventIdRange().check(events, {}, {})
    assert any(v.rule_id == "R4" for v in vs)
