import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from v2.runtime.runner import run_dsl


def _write(tmp_path, body: str) -> str:
    path = tmp_path / "case.flagdsl.py"
    path.write_text("from v2.runtime.builtins import *\n" + body)
    return str(path)


def _rule_ids(violations):
    return [v.rule_id for v in violations]


def test_r14_flags_vector_pipe_in_c_scope(tmp_path):
    path = _write(tmp_path, """
with SCOPE("C"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
""")

    _, _, violations = run_dsl(path)

    assert "R14" in _rule_ids(violations)


def test_r14_flags_cube_pipe_in_v_scope(tmp_path):
    path = _write(tmp_path, """
with SCOPE("V"):
    SET_FLAG("mte1", "m", 0)
    WAIT_FLAG("mte1", "m", 0)
""")

    _, _, violations = run_dsl(path)

    assert "R14" in _rule_ids(violations)


def test_r14_allows_legacy_k_scope_inference(tmp_path):
    path = _write(tmp_path, """
SET_FLAG("mte2", "v", 0)
WAIT_FLAG("mte2", "v", 0)
""")

    _, sim, violations = run_dsl(path)

    assert all(a.done.is_set() for a in sim.actors)
    assert _rule_ids(violations) == []


def test_r15_flags_vector_issuing_pipe_in_c_scope(tmp_path):
    path = _write(tmp_path, """
with SCOPE("C"):
    SET_CROSS_FLAG("MTE3", 0)
with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
""")

    _, _, violations = run_dsl(path)

    assert "R15" in _rule_ids(violations)


def test_r15_flags_cube_issuing_pipe_in_v_scope(tmp_path):
    path = _write(tmp_path, """
with SCOPE("V"):
    SET_CROSS_FLAG("FIX", 0)
with SCOPE("C"):
    WAIT_CROSS_FLAG(0)
""")

    _, _, violations = run_dsl(path)

    assert "R15" in _rule_ids(violations)


def test_r15_allows_vector_pipe_v_as_cross_set_issuer(tmp_path):
    path = _write(tmp_path, """
with SCOPE("V"):
    SET_CROSS_FLAG("V", 0)
with SCOPE("C"):
    WAIT_CROSS_FLAG(0)
""")

    _, sim, violations = run_dsl(path)

    assert all(a.done.is_set() for a in sim.actors)
    assert _rule_ids(violations) == []
