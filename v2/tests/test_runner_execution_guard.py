import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from v2.runtime.runner import run_dsl


def test_run_dsl_reports_swallowed_auto_invoke_fake_pass(tmp_path):
    dsl = tmp_path / "fake_empty.flagdsl.py"
    dsl.write_text(
        "\n".join([
            "from v2.runtime.builtins import *",
            "def main(arg):",
            "    SET_FLAG('MTE1', 'MTE2', 0)",
            "    WAIT_FLAG('MTE1', 'MTE2', 0)",
            "try:",
            "    main()",
            "except Exception:",
            "    pass",
            "",
        ])
    )

    trace, _sim, violations = run_dsl(str(dsl), stall_limit=20, wait_timeout=0.1)

    assert trace == []
    assert any(v.rule_id == "DSL_EXECUTION" for v in violations)
