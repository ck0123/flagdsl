from flagdsl.rules.pairing import R1_SetWaitPair, R2_CrossFlagScopePair, R12_DeadWait
from flagdsl.ir import Event


def _ev(kind, args, scope, line, iter_ctx=()):
    return Event(kind=kind, args=args, scope=scope, iter_ctx=iter_ctx, line=line)


# ---- R1: set/wait pairing within scope ----

def test_r1_passes_when_set_wait_match():
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("wait_flag", ("mte2", "m", 0), "C", 11),
    ]
    assert R1_SetWaitPair().check(events, {}, {}) == []


def test_r1_fails_when_wait_without_set():
    events = [_ev("wait_flag", ("mte2", "m", 0), "C", 10)]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)
    assert "no preceding set_flag" in vs[0].message.lower()


def test_r1_fails_when_set_without_wait():
    events = [_ev("set_flag", ("mte2", "m", 0), "C", 10)]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


def test_r1_fails_on_src_dst_swap():
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("wait_flag", ("m", "mte2", 0), "C", 11),  # swapped
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


def test_r1_resets_between_scopes():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("set_flag", ("mte2", "m", 0), "C", 2),
        _ev("wait_flag", ("mte2", "m", 0), "C", 3),
        _ev("exit_scope", "C", "K", 4),
        _ev("enter_scope", "V", "K", 5),
        _ev("set_flag", ("mte2", "m", 0), "V", 6),  # fresh scope, OK
        _ev("wait_flag", ("mte2", "m", 0), "V", 7),
        _ev("exit_scope", "V", "K", 8),
    ]
    assert R1_SetWaitPair().check(events, {}, {}) == []


def test_r1_ping_pong_pattern_passes_strict():
    """The critical ping-pong case: pid = i%2; SET_FLAG(mte2,v,pid+2); WAIT_FLAG(mte2,v,pid+2)
    Each iteration is its own bucket — R1 must not flag this."""
    events = []
    for i in range(4):
        pid = i % 2
        eid = pid + 2  # alternates 2,3,2,3
        events.append(_ev("set_flag", ("mte2", "v", eid), "V", 10, iter_ctx=(i,)))
        events.append(_ev("wait_flag", ("mte2", "v", eid), "V", 11, iter_ctx=(i,)))
    assert R1_SetWaitPair().check(events, {}, {}) == []


def test_r1_cross_iter_pairing_is_legal_ping_pong():
    """Cross-iter prefetch: iter N set, iter N+1 wait same eid. Legal."""
    events = [
        _ev("set_flag", ("mte2", "v", 5), "V", 1, iter_ctx=(0,)),
        _ev("wait_flag", ("mte2", "v", 5), "V", 2, iter_ctx=(1,)),
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert vs == [], f"cross-iter pairing (prefetch) should be legal: {vs}"


def test_r1_strict_catches_unmatched_wait():
    """wait references eid never set anywhere → ERROR."""
    events = [
        _ev("set_flag", ("mte2", "v", 5), "V", 1, iter_ctx=(0,)),
        _ev("wait_flag", ("mte2", "v", 99), "V", 2, iter_ctx=(1,)),  # eid 99 never set
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


def test_r1_strict_catches_orphan_set():
    """set never waited anywhere → ERROR."""
    events = [
        _ev("set_flag", ("mte2", "v", 5), "V", 1, iter_ctx=(0,)),
        # No wait at all
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


def test_r1_outer_set_visible_to_inner_iter_waits():
    """Critical real-world pattern: set_flag(0) issued ONCE outside the loop,
    then each iteration waits it. This is legal prefetch-init semantics.
    Without outer-set visibility, R1 would falsely flag this."""
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 1, iter_ctx=()),    # outer
        _ev("wait_flag", ("mte2", "m", 0), "C", 2, iter_ctx=(0,)),  # iter 0
        _ev("wait_flag", ("mte2", "m", 0), "C", 3, iter_ctx=(1,)),  # iter 1
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert vs == [], f"expected outer-set/inner-wait to pass, got: {vs}"


def test_r1_outer_set_must_be_consumed_at_least_once():
    """If outer set is never waited anywhere, R1 should flag it."""
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 1, iter_ctx=()),    # outer, never waited
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)


# ---- R2: cross_flag must pair across different scopes ----

def test_r2_passes_cross_scope_pair():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("exit_scope", "C", "K", 3),
        _ev("enter_scope", "V", "K", 4),
        _ev("wait_cross_flag", (0, ""), "V", 5),
        _ev("exit_scope", "V", "K", 6),
    ]
    assert R2_CrossFlagScopePair().check(events, {}, {}) == []


def test_r2_fails_when_set_without_wait():
    """Total sets > total waits → unbalanced → ERROR."""
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("exit_scope", "C", "K", 3),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)


def test_r2_fails_when_all_in_same_scope():
    """Both set and wait in same scope → lockup."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("wait_cross_flag", (0, ""), "C", 3),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)


def test_r2_passes_ping_pong_async():
    """C sets 4x, V waits 4x — counts match, scopes differ → OK.
    This is the legitimate ping-pong pattern that the strict R2 broke on."""
    events = []
    for _ in range(4):
        events.append(_ev("set_cross_flag", ("FIX", 0, 2), "C", 10))
    for _ in range(4):
        events.append(_ev("wait_cross_flag", (0, ""), "V", 20))
    assert R2_CrossFlagScopePair().check(events, {}, {}) == []


def test_r2_passes_outer_set_inner_wait_pattern():
    """Critical: C sets once (outer), V waits each iteration.
    This is the prefetch-init pattern, count mismatch is legal here."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 1, iter_ctx=()),
        _ev("wait_cross_flag", (0, ""), "V", 2, iter_ctx=(0,)),
        _ev("wait_cross_flag", (0, ""), "V", 3, iter_ctx=(1,)),
        _ev("wait_cross_flag", (0, ""), "V", 4, iter_ctx=(2,)),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert vs == [], f"outer-set/inner-wait should pass: {vs}"


def test_r2_fails_on_count_mismatch():
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 1),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("wait_cross_flag", (0, ""), "V", 3),  # only 1 wait for 2 sets
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)


# ---- R12: wait_flag references eventId never set anywhere ----


# ---- R12: wait_flag references eventId never set anywhere ----

def test_r12_fails_when_wait_never_set_anywhere():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("wait_flag", ("mte2", "m", 99), "C", 2),  # never set in entire kernel
        _ev("exit_scope", "C", "K", 3),
    ]
    vs = R12_DeadWait().check(events, {}, {})
    assert any(v.rule_id == "R12" for v in vs)


def test_r12_passes_when_set_exists_anywhere():
    events = [
        _ev("set_flag", ("mte2", "m", 5), "C", 1),
        _ev("wait_flag", ("mte2", "m", 5), "V", 10),  # different scope but set exists
    ]
    vs = R12_DeadWait().check(events, {}, {})
    # R1 may fire here (wait in V without set in V), but R12 should NOT
    assert not any(v.rule_id == "R12" for v in vs)
