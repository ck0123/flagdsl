from flagdsl.builtins import (
    SCOPE, SET_FLAG, WAIT_FLAG, SET_CROSS_FLAG, WAIT_CROSS_FLAG,
    BARRIER_ALL, SERIAL, CEILDIV, IF_THEN_ELSE,
    _S, _reset,
)


def test_set_flag_records_event():
    _reset()
    SET_FLAG("mte2", "m", 0)
    assert len(_S.events) == 1
    kind, args, scope, line = _S.events[0]
    assert kind == "set_flag"
    assert args == ("mte2", "m", 0)
    assert scope == "K"  # kernel-level, no scope entered


def test_scope_context_records_enter_exit():
    _reset()
    with SCOPE("C"):
        SET_FLAG("mte2", "m", 0)
    assert len(_S.events) == 3
    assert _S.events[0][0] == "enter_scope"
    assert _S.events[0][1] == "C"
    assert _S.events[1][0] == "set_flag"
    assert _S.events[1][2] == "C"
    assert _S.events[2][0] == "exit_scope"


def test_serial_returns_real_range():
    _reset()
    assert list(SERIAL(3)) == [0, 1, 2]


def test_ceildiv_rounds_up():
    assert CEILDIV(7, 3) == 3
    assert CEILDIV(6, 3) == 2
    assert CEILDIV(1, 64) == 1


def test_if_then_else_returns_branch():
    assert IF_THEN_ELSE(True, 1, 2) == 1
    assert IF_THEN_ELSE(False, 1, 2) == 2


def test_barrier_all_records():
    _reset()
    BARRIER_ALL()
    assert _S.events[0][0] == "barrier_all"


def test_cross_flag_records_with_scope():
    _reset()
    with SCOPE("C"):
        SET_CROSS_FLAG("FIX", 0)
    with SCOPE("V"):
        WAIT_CROSS_FLAG(0)
    assert _S.events[0][2] == "C"
    # WAIT_CROSS_FLAG inside V scope
    wait_evt = next(e for e in _S.events if e[0] == "wait_cross_flag")
    assert wait_evt[2] == "V"
