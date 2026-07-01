"""Mutation smoke test: inject known bugs and verify rules catch them.

Key design: tests bypass the verifier (which catches structural mismatches first)
by writing orig + dsl pairs that are *structurally identical* but contain a
semantic bug only rules can catch. Each test asserts the expected rule fires.

This validates rule recall — the 28-file regression validates precision.
"""
import pytest
from pathlib import Path
from flagdsl import check
from flagdsl.rules import (
    R1_SetWaitPair, R2_CrossFlagScopePair, R3_PipeLiteral, R12_DeadWait,
    ALL_RULES,
)
from flagdsl.ir import Event


def _ev(kind, args, scope, line, iter_ctx=()):
    return Event(kind=kind, args=args, scope=scope, iter_ctx=iter_ctx, line=line)


# ============ R1 recall tests ============

def test_R1_catches_wait_without_set():
    """wait_flag with no preceding set → R1 ERROR."""
    events = [
        _ev("wait_flag", ("mte2", "v", 5), "V", 10),
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" and v.severity.name == "ERROR" for v in vs)


def test_R1_catches_set_without_wait():
    """set_flag with no following wait → R1 ERROR."""
    events = [
        _ev("set_flag", ("mte2", "v", 5), "V", 10),
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


def test_R1_catches_eid_mismatch():
    """set(5) then wait(6) — eid mismatch → R1 ERROR on wait."""
    events = [
        _ev("set_flag", ("mte2", "v", 5), "V", 10),
        _ev("wait_flag", ("mte2", "v", 6), "V", 11),  # different eid
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


def test_R1_catches_src_dst_swap():
    """set(mte2,v) + wait(v,mte2) — pipe direction reversed → R1 ERROR."""
    events = [
        _ev("set_flag", ("mte2", "v", 5), "V", 10),
        _ev("wait_flag", ("v", "mte2", 5), "V", 11),  # swapped
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


def test_R1_catches_duplicate_set_in_same_iter():
    """Two set_flag(5) in same iter without wait → R1 ERROR."""
    events = [
        _ev("set_flag", ("mte2", "v", 5), "V", 10, iter_ctx=(0,)),
        _ev("set_flag", ("mte2", "v", 5), "V", 11, iter_ctx=(0,)),
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


# ============ R2 recall tests ============

def test_R2_catches_wait_without_set():
    """wait_cross_flag(0) with no set anywhere → R2 ERROR."""
    events = [
        _ev("wait_cross_flag", (0, ""), "V", 10),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)


def test_R2_catches_set_without_wait():
    """set_cross_flag with no wait anywhere → R2 ERROR."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 10),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)


def test_R2_catches_same_scope_lockup():
    """Both set and wait in scope C → R2 ERROR (same-scope lockup)."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 10),
        _ev("wait_cross_flag", (0, ""), "C", 11),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)


def test_R2_catches_count_mismatch():
    """2 sets + 1 wait → R2 ERROR (count mismatch)."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 10),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 11),
        _ev("wait_cross_flag", (0, ""), "V", 12),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)


# ============ R3 recall tests ============

def test_R3_catches_typo_pipe_name():
    """'mt2' (typo for mte2) → R3 WARN."""
    events = [
        _ev("set_flag", ("mt2", "m", 5), "C", 10),
    ]
    vs = R3_PipeLiteral().check(events, {}, {})
    assert any(v.rule_id == "R3" for v in vs)


def test_R3_suggests_typo_fix():
    """R3 should suggest 'mte2' when input is 'mt2'."""
    events = [_ev("set_flag", ("mt2", "m", 5), "C", 10)]
    vs = R3_PipeLiteral().check(events, {}, {})
    r3 = [v for v in vs if v.rule_id == "R3"]
    assert r3
    assert "mte2" in r3[0].suggestion


# ============ R12 recall tests ============

def test_R12_catches_dead_wait():
    """wait_flag referencing eid never set anywhere → R12 ERROR."""
    events = [
        _ev("set_flag", ("mte2", "m", 5), "C", 1),
        _ev("wait_flag", ("mte2", "m", 99), "C", 2),  # 99 never set
    ]
    vs = R12_DeadWait().check(events, {}, {})
    assert any(v.rule_id == "R12" for v in vs)


# ============ Integration: orig + DSL structural identity ============

def test_full_check_catches_dropped_set_via_verifier(tmp_path):
    """When DSL drops a flag op, verifier catches it (structural check).

    This documents the layering: verifier is the first line of defense."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        'from tilelang import language as T\n'
        'with T.Scope("C"):\n'
        '    T.set_cross_flag("FIX", 0, mode=2)\n'
        'with T.Scope("V"):\n'
        '    T.wait_cross_flag(0)\n'
    )
    dsl.write_text(
        'from flagdsl.builtins import *\n'
        'with SCOPE("C"):\n'
        '    pass  # SET_CROSS_FLAG dropped\n'
        'with SCOPE("V"):\n'
        '    WAIT_CROSS_FLAG(0)\n'
    )
    r = check(str(orig), str(dsl))
    assert not r.is_clean()
    # Verifier catches the structural mismatch
    assert len(r.verifier_failures) > 0


def test_full_check_catches_semantic_bug_via_R2(tmp_path):
    """When orig and DSL are structurally identical but both have a same-scope
    cross_flag lockup, R2 catches it."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    # Both orig and DSL have the bug: set + wait cross_flag in same scope
    orig.write_text(
        'from tilelang import language as T\n'
        'with T.Scope("C"):\n'
        '    T.set_cross_flag("FIX", 0, mode=2)\n'
        '    T.wait_cross_flag(0)\n'  # same scope — lockup
    )
    dsl.write_text(
        'from flagdsl.builtins import *\n'
        'with SCOPE("C"):\n'
        '    SET_CROSS_FLAG("FIX", 0, mode=2)\n'
        '    WAIT_CROSS_FLAG(0)\n'
    )
    r = check(str(orig), str(dsl))
    # Verifier passes (structurally identical), R2 catches semantic bug
    assert len(r.verifier_failures) == 0
    rules = {v.rule_id for v in r.errors}
    assert "R2" in rules, f"same-scope lockup should trigger R2, got: {rules}"


def test_clean_kernel_passes(tmp_path):
    """Sanity: clean orig + clean DSL → 0 violations."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        'from tilelang import language as T\n'
        'with T.Scope("C"):\n'
        '    T.set_cross_flag("FIX", 0, mode=2)\n'
        'with T.Scope("V"):\n'
        '    T.wait_cross_flag(0)\n'
    )
    dsl.write_text(
        'from flagdsl.builtins import *\n'
        'with SCOPE("C"):\n'
        '    SET_CROSS_FLAG("FIX", 0, mode=2)\n'
        'with SCOPE("V"):\n'
        '    WAIT_CROSS_FLAG(0)\n'
    )
    r = check(str(orig), str(dsl))
    assert r.is_clean(), f"clean kernel should pass, got: {r.violations}"
