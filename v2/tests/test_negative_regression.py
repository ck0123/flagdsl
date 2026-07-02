"""Negative regression: buggy DSL fixtures MUST produce violations.

Counterpart to test_fixture_regression.py (which asserts 0 violations on the
known-good fixtures). Each fixture in tests/fixtures/dsl_negative/ encodes a
realistic bug (event id mismatch, scope/pipe misuse, etc.) and must trigger at
least one violation from the expected rule set.

This is the fast layer of bug-detection coverage — no LLM, no opencode; it just
locks in that v2 rules + simulator still flag the bug after refactors.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from v2.runtime.runner import run_dsl


FIXTURE_DIR = ROOT / "tests" / "fixtures" / "dsl_negative"

# fixture name -> set of rule_ids that MUST appear in violations
EXPECTED_RULES = {
    "elementwise_add_eventid_bug.flagdsl.py": {"R12", "DEADLOCK"},
}


FIXTURES = sorted(FIXTURE_DIR.glob("*.flagdsl.py"))


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.name)
def test_buggy_fixture_produces_expected_violations(fixture):
    _, _, violations = run_dsl(str(fixture), stall_limit=300, wait_timeout=0.5)

    expected = EXPECTED_RULES.get(fixture.name)
    assert expected is not None, (
        f"{fixture.name} has no expected rule mapping; add it to EXPECTED_RULES"
    )

    assert len(violations) > 0, (
        f"{fixture.name} is supposed to be buggy but produced 0 violations "
        f"— either the bug was accidentally fixed or the rules regressed"
    )

    actual_rules = {v.rule_id for v in violations}
    missing = expected - actual_rules
    assert not missing, (
        f"{fixture.name} expected {expected}, got {actual_rules}; "
        f"missing {missing}; violations={[repr(v) for v in violations]}"
    )
