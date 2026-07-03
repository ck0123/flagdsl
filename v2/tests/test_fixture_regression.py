import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from v2.runtime.runner import (
    dsl_mentions_flag_calls,
    flag_instructions_from_sim,
    run_dsl,
)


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

    if dsl_mentions_flag_calls(str(fixture)):
        flag_instrs = flag_instructions_from_sim(sim)
        assert flag_instrs != [], (
            f"{fixture.name} contains flag calls but recorded 0 dispatched "
            "flag instructions; this is an empty-execution fake pass"
        )
        assert trace != [], (
            f"{fixture.name} recorded {len(flag_instrs)} dispatched flag "
            "instructions but produced 0 runtime trace events"
        )

    assert violations == [], (
        f"{fixture.name} produced {len(violations)} violation(s), "
        f"trace={len(trace)}:\n{_format_violations(violations)}"
    )
