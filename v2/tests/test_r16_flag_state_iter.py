import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from v2.model.arch_config import load_arch
from v2.model.ir import TraceEvent
from v2.rules.r16_flag_state_iter import R16_FlagStateIter


def _ev(clock, unit, kind, args, iter_ctx=(), line=1):
    return TraceEvent(
        core_id=0, unit=unit, iter_ctx=iter_ctx,
        kind=kind, args=args, line=line, clock=clock,
    )


def test_r16_catches_intra_overwrite_before_wait():
    trace = [
        _ev(1, "VEC0.MTE2", "set_flag", ("MTE2", "VEC", 0), (0,), 10),
        _ev(2, "VEC0.MTE2", "set_flag", ("MTE2", "VEC", 0), (1,), 11),
        _ev(3, "VEC0.VEC", "wait_flag", ("MTE2", "VEC", 0), (1,), 12),
    ]

    vs = R16_FlagStateIter().check(trace=trace, arch=load_arch("a2a3"))

    assert len(vs) == 1
    assert "overwritten" in vs[0].message
    assert vs[0].line == 11


def test_r16_catches_backward_iter_wait():
    trace = [
        _ev(1, "VEC0.MTE2", "set_flag", ("MTE2", "VEC", 0), (1,), 10),
        _ev(2, "VEC0.VEC", "wait_flag", ("MTE2", "VEC", 0), (0,), 12),
    ]

    vs = R16_FlagStateIter().check(trace=trace, arch=load_arch("a2a3"))

    assert len(vs) == 1
    assert "iter_ctx mismatch" in vs[0].message


def test_r16_allows_same_iter_prefix_and_next_iter():
    trace = [
        _ev(1, "VEC0.MTE2", "set_flag", ("MTE2", "VEC", 0), (), 10),
        _ev(2, "VEC0.VEC", "wait_flag", ("MTE2", "VEC", 0), (0,), 11),
        _ev(3, "VEC0.MTE2", "set_flag", ("MTE2", "VEC", 0), (0,), 12),
        _ev(4, "VEC0.VEC", "wait_flag", ("MTE2", "VEC", 0), (1,), 13),
    ]

    vs = R16_FlagStateIter().check(trace=trace, arch=load_arch("a2a3"))

    assert vs == []


def test_r16_allows_nested_loop_carry_to_next_sibling_iter():
    trace = [
        _ev(1, "CUBE.MTE1", "set_flag", ("MTE1", "MTE2", 0), (0, 0, 3), 10),
        _ev(2, "CUBE.MTE2", "wait_flag", ("MTE1", "MTE2", 0), (0, 1), 11),
    ]

    vs = R16_FlagStateIter().check(trace=trace, arch=load_arch("a2a3"))

    assert vs == []


def test_r16_allows_nested_loop_carry_to_next_outer_iter():
    trace = [
        _ev(1, "CUBE.MTE1", "set_flag", ("MTE1", "MTE2", 0), (0, 4, 3), 10),
        _ev(2, "CUBE.MTE2", "wait_flag", ("MTE1", "MTE2", 0), (1,), 11),
    ]

    vs = R16_FlagStateIter().check(trace=trace, arch=load_arch("a2a3"))

    assert vs == []


def test_r16_catches_cross_broadcast_overwrite():
    trace = [
        _ev(1, "CUBE.CUBE", "set_cross_flag", (None, 0, 2), (0,), 10),
        _ev(2, "VEC0.VEC", "wait_cross_flag", ("CUBE", 0, 2), (0,), 20),
        _ev(3, "CUBE.CUBE", "set_cross_flag", (None, 0, 2), (1,), 11),
    ]

    vs = R16_FlagStateIter().check(trace=trace, arch=load_arch("a2a3"))

    assert len(vs) == 1
    assert "overwritten" in vs[0].message
    assert "VEC[1]" in vs[0].message
