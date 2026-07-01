"""Public API surface tests. These are the contracts agents rely on."""
from flagdsl import check, CheckResult, Severity
from flagdsl.ir import Violation


def test_check_returns_result_on_clean(tmp_path):
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
        "    T.wait_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"
    )
    result = check(str(orig), str(dsl))
    assert isinstance(result, CheckResult)
    assert result.is_clean()
    assert result.errors == []


def test_check_returns_violations_on_real_bug(tmp_path):
    """When DSL drops a flag op that orig has, the verifier catches it first
    (as VERIFIER violation, before R1 fires). This test confirms that path."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
        "    T.wait_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        # missing WAIT_FLAG — verifier flags dropped signature
    )
    result = check(str(orig), str(dsl))
    assert not result.is_clean()
    # Verifier catches it before R1 gets a chance
    assert any(v.rule_id == "VERIFIER" for v in result.errors)


def test_check_reports_r1_when_structurally_correct_but_logically_broken(tmp_path):
    """If DSL is structurally correct but has a logic bug (e.g. wait without
    set, both signatures preserved), R1 fires through the rule engine."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
        "    T.wait_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"   # wait without set, structurally OK
        "    SET_FLAG('mte2', 'm', 0)\n"
    )
    result = check(str(orig), str(dsl))
    # verifier passes (signatures match), but R1 catches the order bug
    assert any(v.rule_id == "R1" for v in result.errors)


def test_check_result_to_dict_is_json_serializable():
    import json
    v = Violation(rule_id="R1", severity=Severity.ERROR, line=10, message="x", suggestion="y")
    result = CheckResult(violations=[v])
    d = result.to_dict()
    json.dumps(d)
    assert d["violations"][0]["rule_id"] == "R1"
    assert d["is_clean"] is False


def test_check_result_clean_to_dict():
    result = CheckResult(violations=[])
    d = result.to_dict()
    assert d["is_clean"] is True
    assert d["violations"] == []


def test_check_catches_dsl_syntax_error_as_verifier_violation(tmp_path):
    """Agent-written DSL may have syntax errors — must not crash, must report."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text("from tilelang import language as T\nT.set_flag('mte2', 'm', 0)\n")
    dsl.write_text("from flagdsl.builtins import *\nSET_FLAG('mte2', 'm', 0\n")  # missing close paren
    result = check(str(orig), str(dsl))
    assert any(v.rule_id == "VERIFIER" for v in result.errors)
    assert result.errors[0].severity == Severity.ERROR


def test_check_catches_orig_syntax_error(tmp_path):
    """If orig has syntax error (rare but possible), still report cleanly."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text("def broken(:\n")  # syntax error
    dsl.write_text("from flagdsl.builtins import *\nSET_FLAG('mte2', 'm', 0)\n")
    result = check(str(orig), str(dsl))
    assert any(v.rule_id == "VERIFIER" for v in result.errors)


def test_check_warn_and_error_partition():
    """result.warnings only has WARN; result.errors only has ERROR."""
    v1 = Violation(rule_id="R1", severity=Severity.ERROR, line=1, message="e")
    v2 = Violation(rule_id="R3", severity=Severity.WARN, line=2, message="w")
    v3 = Violation(rule_id="VERIFIER", severity=Severity.ERROR, line=3, message="v")
    result = CheckResult(violations=[v1, v2, v3])
    assert len(result.errors) == 2
    assert len(result.warnings) == 1
    assert len(result.verifier_failures) == 1
