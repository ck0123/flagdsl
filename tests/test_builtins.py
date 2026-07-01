from flagdsl.builtins import (
    SCOPE, SET_FLAG, WAIT_FLAG, SET_CROSS_FLAG, WAIT_CROSS_FLAG,
    BARRIER_ALL, SERIAL, CEILDIV, IF_THEN_ELSE,
    _S, _reset,
)


def test_set_flag_records_event():
    _reset()
    SET_FLAG("mte2", "m", 0)
    assert len(_S.events) == 1
    kind, args, scope, iter_ctx, line = _S.events[0]
    assert kind == "set_flag"
    assert args == ("mte2", "m", 0)
    assert scope == "K"
    assert iter_ctx == ()


def test_set_flag_inside_loop_records_iter_ctx():
    """Critical: events inside a loop carry iter_ctx so rules can analyze per-iter."""
    _reset()
    for i in SERIAL(3):
        SET_FLAG("mte2", "m", i)
    # 3 events with iter_ctx = (0,), (1,), (2,)
    iter_ctxs = [e[3] for e in _S.events]
    assert iter_ctxs == [(0,), (1,), (2,)]
    eids = [e[1][2] for e in _S.events]
    assert eids == [0, 1, 2]


def test_set_flag_inside_nested_loop_records_full_iter_ctx():
    _reset()
    for i in SERIAL(2):
        for j in SERIAL(2):
            SET_FLAG("mte2", "m", i * 10 + j)
    iter_ctxs = [e[3] for e in _S.events]
    assert iter_ctxs == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_pid_mod_2_pattern_resolves_to_real_eids():
    """The ping-pong pattern: pid = i % 2; SET_FLAG(..., pid+2)
    should record real eid values 2 and 3 alternating."""
    _reset()
    for i in SERIAL(4):
        pid = i % 2
        SET_FLAG("mte2", "v", pid + 2)
    eids = [e[1][2] for e in _S.events]
    assert eids == [2, 3, 2, 3]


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
