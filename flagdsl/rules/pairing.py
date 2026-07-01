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
        """Stream-scan events in order, tracking set_flag pending state per
        (scope, iter_ctx). Outer (iter_ctx=()) sets remain visible to inner
        iterations; inner sets are scoped to their iter_ctx.

        Concretely: when we see wait_flag(args, scope, iter_ctx), we look for
        a pending set with same args at:
          1. (scope, iter_ctx) — same iter
          2. (scope, ()) — outer (loop-less) context
        If found, consume (prefer same-iter; outer remains for future iters).
        """
        # pending[(scope, iter_ctx)][args] = line
        pending = defaultdict(dict)
        # outer_residual: track which (scope, args) are outer sets, so we don't
        # error on them at end-of-stream (they may be consumed by future iters
        # that we don't see in this analysis pass).
        outer_sets = defaultdict(dict)  # (scope, ()) -> {args: line}
        # outer_consumed: which outer sets have been matched by a wait anywhere
        outer_consumed = set()  # (scope, args)

        vs = []
        for e in events:
            if e.kind == "set_flag":
                key = (e.scope, e.iter_ctx)
                if e.args in pending[key]:
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=e.line,
                        message=f"set_flag{e.args} at L{pending[key][e.args]} already pending in "
                                f"scope={e.scope} iter={e.iter_ctx}, second set at L{e.line} without "
                                f"intervening wait",
                        suggestion="insert wait_flag or remove duplicate set_flag"))
                pending[key][e.args] = e.line
                if not e.iter_ctx:
                    outer_sets[(e.scope, ())][e.args] = e.line
            elif e.kind == "wait_flag":
                key = (e.scope, e.iter_ctx)
                # Prefer same-iter set
                if e.args in pending[key]:
                    del pending[key][e.args]
                # Fall back to outer (loop-less) set
                elif not e.iter_ctx and e.args in pending[(e.scope, ())]:
                    del pending[(e.scope, ())][e.args]
                elif e.iter_ctx and e.args in outer_sets[(e.scope, ())]:
                    outer_consumed.add((e.scope, e.args))
                else:
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=e.line,
                        message=f"wait_flag{e.args} at L{e.line} has no preceding set_flag "
                                f"in scope={e.scope} iter={e.iter_ctx} (and no outer set visible)",
                        suggestion=f"add set_flag{e.args} before this wait"))

        # Residual pending: same-iter sets that were never consumed
        for (scope, itc), args_map in pending.items():
            for args, line in args_map.items():
                if itc:  # inner iter set never consumed
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=line,
                        message=f"set_flag{args} at L{line} in scope={scope} iter={itc} "
                                f"has no matching wait_flag",
                        suggestion=f"add wait_flag{args} or wrap in same iter_ctx"))
                else:  # outer set — must be consumed by at least one wait
                    if (scope, args) not in outer_consumed:
                        vs.append(Violation(
                            rule_id="R1", severity=Severity.ERROR, line=line,
                            message=f"set_flag{args} at L{line} in scope={scope} (outer) "
                                    f"has no matching wait_flag",
                            suggestion=f"add wait_flag{args}"))
        return vs


class R2_CrossFlagScopePair(Rule):
    """R2: for each cross_flag eid, the count of set_cross_flag and wait_cross_flag
    must match, and they must occur in different scopes.

    Cross-scope flag is asynchronous: C sets, V waits (later, in a separate code path).
    So we don't enforce strict alternation in event-stream order — only that:
      (a) total sets == total waits per eid
      (b) sets and waits for the same eid are not exclusively in the same scope
    """
    id = "R2"

    def check(self, events, buffers, address_map):
        # Per-eid: count sets and waits per scope
        # eid -> {"set": {scope: count}, "wait": {scope: count}}
        per_eid = {}
        for e in events:
            if e.kind == "set_cross_flag":
                _, flag, _ = e.args
                d = per_eid.setdefault(flag, {"set": {}, "wait": {}, "set_lines": [], "wait_lines": []})
                d["set"][e.scope] = d["set"].get(e.scope, 0) + 1
                d["set_lines"].append(e.line)
            elif e.kind == "wait_cross_flag":
                flag = e.args[0]
                d = per_eid.setdefault(flag, {"set": {}, "wait": {}, "set_lines": [], "wait_lines": []})
                d["wait"][e.scope] = d["wait"].get(e.scope, 0) + 1
                d["wait_lines"].append(e.line)

        vs = []
        for flag, d in per_eid.items():
            total_set = sum(d["set"].values())
            total_wait = sum(d["wait"].values())
            if total_set == 0:
                # wait without any set anywhere
                for line in d["wait_lines"]:
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=line,
                        message=f"wait_cross_flag({flag}) at L{line} has no set_cross_flag anywhere",
                        suggestion=f"add set_cross_flag(..., {flag}) in the other scope"))
                continue
            if total_wait == 0:
                for line in d["set_lines"]:
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=line,
                        message=f"set_cross_flag({flag}) at L{line} has no wait_cross_flag anywhere",
                        suggestion=f"add wait_cross_flag({flag}) in the other scope"))
                continue
            # Count mismatch
            if total_set != total_wait:
                vs.append(Violation(
                    rule_id="R2", severity=Severity.ERROR, line=d["set_lines"][0],
                    message=f"cross_flag({flag}): {total_set} set_cross_flag vs {total_wait} wait_cross_flag "
                            f"(counts must match)",
                    suggestion="each set must be paired with exactly one wait"))
            # All sets AND all waits in same scope = same-scope lockup
            set_scopes = set(d["set"].keys())
            wait_scopes = set(d["wait"].keys())
            if set_scopes == wait_scopes and len(set_scopes) == 1:
                only_scope = next(iter(set_scopes))
                vs.append(Violation(
                    rule_id="R2", severity=Severity.ERROR, line=d["set_lines"][0],
                    message=f"cross_flag({flag}): all sets and waits in scope {only_scope} "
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
