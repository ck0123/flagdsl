import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from v2.runtime.runner import run_dsl


FIXTURE_DIR = ROOT / "tests" / "fixtures" / "dsl"
FIXTURES = sorted(FIXTURE_DIR.glob("*.flagdsl.py"))


def _format_violations(violations):
    return "\n".join(repr(v) for v in violations)


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.name)
def test_fixture_runs_without_v2_violations(fixture):
    trace, sim, violations = run_dsl(
        str(fixture),
        stall_limit=300,
        wait_timeout=0.5,
    )

    waiting = [a.name for a in sim.actors if not a.done.is_set()]
    assert waiting == [], f"{fixture.name} left actors waiting: {waiting}"
    assert violations == [], (
        f"{fixture.name} produced {len(violations)} violation(s), "
        f"trace={len(trace)}:\n{_format_violations(violations)}"
    )
