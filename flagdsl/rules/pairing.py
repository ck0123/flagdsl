"""Layer 1 pairing rules: R1, R2, R12.

These are the most common agent mistakes and the hardest to debug at runtime.

R1 uses iter_ctx-aware bucketing: events in different loop iterations are
analyzed independently. This makes the ping-pong pattern (pid = i % 2) work
correctly — iter=0 eid=2 and iter=1 eid=3 don't conflict.
"""
from collections import defaultdict

from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity


class R1_SetWaitPair(Rule):
    """R1: every wait_flag(src,dst,eid) must have a set_flag(src,dst,eid)
    in the same (scope, iter_ctx) bucket; every set must be consumed by a wait
    within the same bucket.

    Iteration-aware: events in different iterations of a loop are independent
    buckets. So `for i in SERIAL(N): pid = i%2; SET_FLAG(..., pid+2); WAIT_FLAG(..., pid+2)`
    is analyzed as N independent buckets, each with a single set+wait pair.
    """
    id = "R1"

    def check(self, events, buffers, address_map):
        """Stream-scan events in order, tracking pending set_flags by scope.

        Visibility rules for wait_flag consuming a set_flag with same args:
          1. Same (scope, iter_ctx) — strict per-iter pairing (preferred)
          2. Any earlier event's set in the same scope — visible regardless of
             iter_ctx (cross-iter prefetch, post-loop drain, etc.)

        Outer-set (iter_ctx=()) is special: never depleted (one set, many waits
        in different iters is legal — prefetch-init).
        """
        # pending[scope][args] = list of (iter_ctx, line), FIFO order
        pending = defaultdict(lambda: defaultdict(list))
        consumed_keys = set()  # (scope, args, iter_ctx, line) for non-outer sets
        outer_consumed = set()  # (scope, args) — outer sets consumed at least once

        vs = []
        for e in events:
            if e.kind == "set_flag":
                key = (e.scope, e.iter_ctx)
                # Hardware semantics: a new set_flag with same (src,dst,eid)
                # overrides any pending one (the old signal is discarded).
                # BUT: this is only legal at the *same iter_ctx level* — within
                # one iter, re-set without wait is a bug. Across iters, the
                # new set naturally replaces the old (loop unrolling semantics).
                #
                # So: same iter_ctx + unconsumed prior set = ERROR (real bug).
                # Different iter_ctx + prior unconsumed set = OK (overwrite).
                prior_unconsumed_same_iter = [
                    (itc, ln) for (itc, ln) in pending[e.scope].get(e.args, [])
                    if itc == e.iter_ctx
                    and (e.iter_ctx and (e.scope, e.args, itc, ln) not in consumed_keys
                         or not e.iter_ctx and (e.scope, e.args) not in outer_consumed)
                ]
                if prior_unconsumed_same_iter:
                    prev_line = prior_unconsumed_same_iter[-1][1]
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=e.line,
                        message=f"set_flag{e.args} at L{prev_line} already pending in "
                                f"scope={e.scope} iter={e.iter_ctx}, second set at L{e.line} without "
                                f"intervening wait",
                        suggestion="insert wait_flag or remove duplicate set_flag"))
                else:
                    # Cross-iter overwrite: remove earlier unconsumed entries for
                    # same args (they're superseded by this new set)
                    new_pending = []
                    for (itc, ln) in pending[e.scope].get(e.args, []):
                        if itc == e.iter_ctx:
                            new_pending.append((itc, ln))  # already consumed (or same iter)
                        elif itc and (e.scope, e.args, itc, ln) in consumed_keys:
                            new_pending.append((itc, ln))  # keep consumed records
                        elif not itc and (e.scope, e.args) in outer_consumed:
                            new_pending.append((itc, ln))
                        # else: drop — superseded by new set
                    pending[e.scope][e.args] = new_pending
                pending[e.scope][e.args].append((e.iter_ctx, e.line))
                if not e.iter_ctx:
                    outer_consumed.discard((e.scope, e.args))
            elif e.kind == "wait_flag":
                candidates = pending[e.scope].get(e.args, [])
                # Filter: outer-set available if NOT yet outer_consumed (otherwise
                # it's already matched once and shouldn't deplete further);
                # non-outer only if not consumed.
                available = [(itc, ln) for (itc, ln) in candidates
                             if (not itc and (e.scope, e.args) not in outer_consumed)
                             or (itc and (e.scope, e.args, itc, ln) not in consumed_keys)]
                if not available:
                    # Last resort: outer-set that's been consumed once is still
                    # visible (broadcast semantics — multiple waits can match)
                    fallback = [(itc, ln) for (itc, ln) in candidates if not itc]
                    if not fallback:
                        vs.append(Violation(
                            rule_id="R1", severity=Severity.ERROR, line=e.line,
                            message=f"wait_flag{e.args} at L{e.line} has no preceding set_flag "
                                    f"in scope={e.scope} iter={e.iter_ctx}",
                            suggestion=f"add set_flag{e.args} before this wait"))
                        continue
                    chosen = fallback[0]
                else:
                    # Prefer same iter_ctx, then earliest (FIFO)
                    same_iter = [(itc, ln) for (itc, ln) in available if itc == e.iter_ctx]
                    chosen = same_iter[0] if same_iter else available[0]
                if chosen[0]:  # non-outer
                    consumed_keys.add((e.scope, e.args, chosen[0], chosen[1]))
                outer_consumed.add((e.scope, e.args))

        # Residual: any set never consumed → ERROR
        for scope, args_map in pending.items():
            for args, candidates in args_map.items():
                for (itc, line) in candidates:
                    if itc and (scope, args, itc, line) in consumed_keys:
                        continue
                    if not itc and (scope, args) in outer_consumed:
                        continue
                    itc_repr = f" iter={itc}" if itc else " (outer)"
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=line,
                        message=f"set_flag{args} at L{line} in scope={scope}{itc_repr} "
                                f"has no matching wait_flag",
                        suggestion=f"add wait_flag{args} (same iter, later iter, or after loop)"))
        return vs


class R2_CrossFlagScopePair(Rule):
    """R2: cross_flag pairs must satisfy:
      (a) For each flag, total set_cross_flag == total wait_cross_flag in distinct
          scopes — OR set count < wait count when set is outer (loop-less) and
          waits are inner (one set, many waits, like R1 outer-set/inner-wait).
      (b) Sets and waits must not all be in the same scope.

    The outer-set/inner-wait pattern is legal: C sets once outside the loop,
    V waits each iteration. We treat (sets_at_iter_ctx=() >= 1, waits_at_iter>0)
    as legal if set_scope != wait_scope.
    """
    id = "R2"

    def check(self, events, buffers, address_map):
        per_flag = {}
        for e in events:
            if e.kind == "set_cross_flag":
                _, flag, _ = e.args
                d = per_flag.setdefault(flag, {"set": [], "wait": []})
                d["set"].append((e.scope, e.iter_ctx, e.line))
            elif e.kind == "wait_cross_flag":
                flag = e.args[0]
                d = per_flag.setdefault(flag, {"set": [], "wait": []})
                d["wait"].append((e.scope, e.iter_ctx, e.line))

        vs = []
        for flag, d in per_flag.items():
            total_set = len(d["set"])
            total_wait = len(d["wait"])

            # Case 1: wait with no set anywhere
            if total_set == 0:
                for scope, itc, line in d["wait"]:
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=line,
                        message=f"wait_cross_flag({flag}) at L{line} has no set_cross_flag anywhere",
                        suggestion=f"add set_cross_flag(..., {flag}) in the other scope"))
                continue
            # Case 2: set with no wait anywhere
            if total_wait == 0:
                for scope, itc, line in d["set"]:
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=line,
                        message=f"set_cross_flag({flag}) at L{line} has no wait_cross_flag anywhere",
                        suggestion=f"add wait_cross_flag({flag}) in the other scope"))
                continue

            # Case 3: outer-set / inner-wait pattern (1 outer set, N inner waits)
            outer_sets = [s for s in d["set"] if not s[1]]
            inner_waits = [w for w in d["wait"] if w[1]]
            if len(outer_sets) == 1 and len(inner_waits) >= 1 and total_set == 1:
                # Legal pattern: one set visible to all iters (cross-scope).
                set_scope = outer_sets[0][0]
                wait_scopes = {w[0] for w in d["wait"]}
                if set_scope in wait_scopes and len(wait_scopes) == 1:
                    only = next(iter(wait_scopes))
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=outer_sets[0][2],
                        message=f"cross_flag({flag}): all sets and waits in scope {only} "
                                f"(must be cross-scope)",
                        suggestion="move set or wait to a different scope"))
                continue

            # Case 4: count mismatch (not outer-set pattern)
            if total_set != total_wait:
                vs.append(Violation(
                    rule_id="R2", severity=Severity.ERROR, line=d["set"][0][2],
                    message=f"cross_flag({flag}): {total_set} set_cross_flag vs {total_wait} wait_cross_flag "
                            f"(counts must match, or use outer-set/inner-wait pattern)",
                    suggestion="each set must be paired with exactly one wait, OR set once outside loop"))
                continue

            # Case 5: counts match — verify cross-scope
            set_scopes = {s[0] for s in d["set"]}
            wait_scopes = {w[0] for w in d["wait"]}
            if set_scopes == wait_scopes and len(set_scopes) == 1:
                only = next(iter(set_scopes))
                vs.append(Violation(
                    rule_id="R2", severity=Severity.ERROR, line=d["set"][0][2],
                    message=f"cross_flag({flag}): all sets and waits in scope {only} "
                            f"(must be cross-scope)",
                    suggestion="move set or wait to a different scope"))
        return vs


class R12_DeadWait(Rule):
    """R12: wait_flag(src,dst,eid) whose (src,dst,eid) is never set anywhere in the kernel."""
    id = "R12"

    def check(self, events, buffers, address_map):
        all_sets = {e.args for e in events if e.kind == "set_flag"}
        vs = []
        for e in events:
            if e.kind == "wait_flag" and e.args not in all_sets:
                vs.append(Violation(
                    rule_id="R12", severity=Severity.ERROR, line=e.line,
                    message=f"wait_flag{e.args} at L{e.line} references an eventId "
                            f"that is never set anywhere in the kernel",
                    suggestion="fix the eventId or add the missing set_flag"))
        return vs
