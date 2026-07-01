import pytest
from flagdsl.runner import run_dsl
from flagdsl.builtins import _S, _reset


def test_runner_records_events_in_order(tmp_path):
    dsl = tmp_path / "sample.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"
    )
    events, _, _ = run_dsl(str(dsl))
    kinds = [e[0] for e in events]
    assert kinds == ["enter_scope", "set_flag", "wait_flag", "exit_scope"]


def test_runner_captures_line_numbers(tmp_path):
    dsl = tmp_path / "sample.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"     # L1
        "with SCOPE('C'):\n"                   # L2
        "    SET_FLAG('mte2', 'm', 0)\n"       # L3
    )
    events, _, _ = run_dsl(str(dsl))
    set_evt = [e for e in events if e[0] == "set_flag"][0]
    # 5-tuple: (kind, args, scope, iter_ctx, line)
    assert set_evt[4] == 3


def test_runner_executes_loops(tmp_path):
    dsl = tmp_path / "loop.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "for k in SERIAL(3):\n"
        "    SET_FLAG('mte2', 'm', k)\n"
        "    WAIT_FLAG('mte2', 'm', k)\n"
    )
    events, _, _ = run_dsl(str(dsl))
    sets = [e for e in events if e[0] == "set_flag"]
    waits = [e for e in events if e[0] == "wait_flag"]
    assert len(sets) == 3
    assert len(waits) == 3
    assert sets[0][1] == ("mte2", "m", 0)
    assert sets[2][1] == ("mte2", "m", 2)


def test_runner_isolates_state_between_runs(tmp_path):
    dsl = tmp_path / "x.flagdsl.py"
    dsl.write_text("from flagdsl.builtins import *\nSET_FLAG('mte2', 'm', 0)\n")
    run_dsl(str(dsl))
    events1 = list(_S.events)
    run_dsl(str(dsl))
    events2 = list(_S.events)
    assert events1 == events2  # second run didn't double-record


def test_runner_handles_exec_failure_gracefully(tmp_path):
    dsl = tmp_path / "broken.flagdsl.py"
    dsl.write_text("raise ValueError('boom')\n")
    with pytest.raises(ValueError):
        run_dsl(str(dsl))
    _reset()
