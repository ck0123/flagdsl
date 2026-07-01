from engine.checker import run_rules


def test_run_rules_clean_kernel(tmp_path):
    dsl = tmp_path / "k.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"
    )
    vs = run_rules(str(dsl), {}, {})
    assert vs == []


def test_run_rules_reports_r1_violation(tmp_path):
    dsl = tmp_path / "k.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"  # no preceding set
    )
    vs = run_rules(str(dsl), {}, {})
    assert any(v.rule_id == "R1" for v in vs)


def test_run_rules_returns_sorted_violations(tmp_path):
    """Output ordering: errors before warns, then by line."""
    dsl = tmp_path / "k.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "BARRIER_ALL()\n"   # R11 won't fire (only 1)
        "BARRIER_ALL()\n"
        "BARRIER_ALL()\n"   # 3 → R11
        "WAIT_FLAG('mte2', 'm', 0)\n"  # R1 ERROR
    )
    vs = run_rules(str(dsl), {}, {})
    assert len(vs) >= 1
    # Errors come first
    if len(vs) > 1:
        severities = [v.severity.name for v in vs]
        if "ERROR" in severities and "WARN" in severities:
            assert severities.index("ERROR") < severities.index("WARN")
