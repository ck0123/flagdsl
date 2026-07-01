from flagdsl.ir import Event, Violation, Severity


def test_event_from_tuple():
    e = Event.from_tuple(("set_flag", ("mte2", "m", 0), "C", 42))
    assert e.kind == "set_flag"
    assert e.args == ("mte2", "m", 0)
    assert e.scope == "C"
    assert e.line == 42


def test_event_pretty_str():
    e = Event(kind="set_flag", args=("mte2", "m", 0), scope="C", line=42)
    s = str(e)
    assert "set_flag" in s
    assert "L42" in s
    assert "C" in s


def test_violation_sort_order():
    v1 = Violation(rule_id="R1", severity=Severity.ERROR, line=10, message="x")
    v2 = Violation(rule_id="R3", severity=Severity.WARN, line=5, message="y")
    v3 = Violation(rule_id="R2", severity=Severity.ERROR, line=15, message="z")
    sorted_vs = sorted([v1, v2, v3])
    # Errors before warns; within same severity, by line
    assert sorted_vs[0].severity == Severity.ERROR
    assert sorted_vs[1].severity == Severity.ERROR
    assert sorted_vs[2].severity == Severity.WARN
    assert sorted_vs[0].line == 10
    assert sorted_vs[1].line == 15


def test_violation_str_has_severity_and_line():
    v = Violation(rule_id="R1", severity=Severity.ERROR, line=42, message="boom")
    s = str(v)
    assert "ERROR" in s
    assert "R1" in s
    assert "L42" in s


def test_violation_str_includes_suggestion_when_set():
    v = Violation(rule_id="R1", severity=Severity.ERROR, line=1, message="x", suggestion="fix it")
    s = str(v)
    assert "fix it" in s
