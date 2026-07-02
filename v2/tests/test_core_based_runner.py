import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from v2.runtime.runner import run_dsl


def _write(tmp_path, body: str) -> str:
    path = tmp_path / "case.flagdsl.py"
    path.write_text("from v2.runtime.builtins import *\n" + body)
    return str(path)


def test_v_scope_intra_flags_are_per_vector_core(tmp_path):
    path = _write(tmp_path, """
with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
""")
    trace, sim, violations = run_dsl(path)

    assert all(a.done.is_set() for a in sim.actors)
    assert violations == []
    assert [e.unit for e in trace if e.kind == "set_flag"] == [
        "VEC0.MTE2", "VEC1.MTE2",
    ]
    assert [e.unit for e in trace if e.kind == "wait_flag"] == [
        "VEC0.VEC", "VEC1.VEC",
    ]


def test_c_to_v_cross_flag_broadcast_counts_all_vector_cores(tmp_path):
    path = _write(tmp_path, """
with SCOPE("C"):
    SET_CROSS_FLAG("FIX", 0)
with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
""")
    trace, sim, violations = run_dsl(path)

    assert all(a.done.is_set() for a in sim.actors)
    assert [v.rule_id for v in violations] == []
    assert len([e for e in trace if e.kind == "set_cross_flag"]) == 1
    assert len([e for e in trace if e.kind == "wait_cross_flag"]) == 2


def test_k_scope_legacy_flags_execute_once(tmp_path):
    path = _write(tmp_path, """
SET_FLAG("mte2", "v", 0)
WAIT_FLAG("mte2", "v", 0)
""")
    trace, sim, violations = run_dsl(path)

    assert all(a.done.is_set() for a in sim.actors)
    assert violations == []
    assert len(trace) == 2
    assert [e.unit for e in trace] == ["VEC0.MTE2", "VEC0.VEC"]


def test_source_issue_order_blocks_producer_runahead(tmp_path):
    path = _write(tmp_path, """
with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
""")
    trace, sim, violations = run_dsl(path)

    assert all(a.done.is_set() for a in sim.actors)
    assert violations == []
    for vec_idx in range(2):
        first_wait = next(
            e for e in trace
            if e.unit == f"VEC{vec_idx}.VEC"
            and e.kind == "wait_flag"
            and e.args == ("MTE2", "VEC", 0)
        )
        second_set = [
            e for e in trace
            if e.unit == f"VEC{vec_idx}.MTE2"
            and e.kind == "set_flag"
            and e.args == ("MTE2", "VEC", 0)
        ][1]
        assert first_wait.clock < second_set.clock
