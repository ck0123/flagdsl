"""Tests for allowlist mechanism."""
import pytest
from pathlib import Path
from flagdsl.allowlist import load_allowlist, apply_allowlist, _parse_yaml_simple
from flagdsl.ir import Violation, Severity


def test_parse_yaml_simple_basic():
    yaml = """\
- file: kernel.flagdsl.py
  rules: [R1, R2]
  reason: "test entry"

- file: another.flagdsl.py
  rules: [R8]
"""
    entries = _parse_yaml_simple(yaml)
    assert len(entries) == 2
    assert entries[0]["file"] == "kernel.flagdsl.py"
    assert entries[0]["rules"] == ["R1", "R2"]
    assert entries[0]["reason"] == "test entry"
    assert entries[1]["file"] == "another.flagdsl.py"
    assert entries[1]["rules"] == ["R8"]


def test_load_allowlist_missing_file(tmp_path):
    """Missing file returns empty list (no crash)."""
    result = load_allowlist(str(tmp_path / "nonexistent.yaml"))
    assert result == []


def test_load_allowlist_real_file(tmp_path):
    yaml_file = tmp_path / "allow.yaml"
    yaml_file.write_text(
        "- file: k.flagdsl.py\n"
        "  rules: [R1]\n"
        "  reason: test\n"
    )
    entries = load_allowlist(str(yaml_file))
    assert len(entries) == 1
    assert entries[0]["file"] == "k.flagdsl.py"


def test_apply_allowlist_downgrades_matching_rule():
    """R1 violation in allowlisted file → downgraded to INFO."""
    violations = [
        Violation(rule_id="R1", severity=Severity.ERROR, line=10, message="bug"),
        Violation(rule_id="R2", severity=Severity.ERROR, line=20, message="bug"),
    ]
    allowlist = [{"file": "k.flagdsl.py", "rules": ["R1"], "reason": "test"}]
    result = apply_allowlist(violations, "k.flagdsl.py", allowlist)
    # R1 downgraded to INFO
    r1 = [v for v in result if v.rule_id == "R1"]
    assert r1[0].severity == Severity.INFO
    assert "[allowlisted]" in r1[0].message
    # R2 untouched
    r2 = [v for v in result if v.rule_id == "R2"]
    assert r2[0].severity == Severity.ERROR


def test_apply_allowlist_no_match_returns_unchanged():
    """Different filename → no downgrade."""
    violations = [
        Violation(rule_id="R1", severity=Severity.ERROR, line=10, message="bug"),
    ]
    allowlist = [{"file": "other.flagdsl.py", "rules": ["R1"]}]
    result = apply_allowlist(violations, "k.flagdsl.py", allowlist)
    assert result[0].severity == Severity.ERROR


def test_apply_allowlist_empty_allowlist():
    """Empty allowlist → all violations pass through."""
    violations = [
        Violation(rule_id="R1", severity=Severity.ERROR, line=10, message="bug"),
    ]
    result = apply_allowlist(violations, "k.flagdsl.py", [])
    assert result[0].severity == Severity.ERROR


def test_apply_allowlist_multiple_rules():
    """Allowlist can list multiple rules for one file."""
    violations = [
        Violation(rule_id="R1", severity=Severity.ERROR, line=1, message="x"),
        Violation(rule_id="R2", severity=Severity.ERROR, line=2, message="x"),
        Violation(rule_id="R5", severity=Severity.WARN, line=3, message="x"),
    ]
    allowlist = [{"file": "k.flagdsl.py", "rules": ["R1", "R5"]}]
    result = apply_allowlist(violations, "k.flagdsl.py", allowlist)
    by_rule = {v.rule_id: v for v in result}
    assert by_rule["R1"].severity == Severity.INFO
    assert by_rule["R2"].severity == Severity.ERROR  # not allowlisted
    assert by_rule["R5"].severity == Severity.INFO  # WARN downgraded too
