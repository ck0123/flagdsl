"""Layer 1 pairing rules: R1, R2, R12.

These are the most common agent mistakes and the hardest to debug at runtime.
"""
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity


class R1_SetWaitPair(Rule):
    """R1: every wait_flag(src,dst,eid) must have a preceding set_flag(src,dst,eid)
    in the same scope; every set must have a matching wait before scope exit."""
    id = "R1"

    def check(self, events, buffers, address_map):
        pending = {}  # (src,dst,eid) -> line
        vs = []
        for e in events:
            if e.kind == "enter_scope":
                pending = {}
            elif e.kind == "set_flag":
                key = e.args
                if key in pending:
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=e.line,
                        message=f"set_flag{key} at L{pending[key]} already pending, "
                                f"second set at L{e.line} without intervening wait",
                        suggestion="insert wait_flag or remove duplicate set_flag"))
                pending[key] = e.line
            elif e.kind == "wait_flag":
                key = e.args
                if key not in pending:
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=e.line,
                        message=f"wait_flag{key} at L{e.line} has no preceding set_flag in scope {e.scope}",
                        suggestion=f"add set_flag{key} before this wait"))
                else:
                    del pending[key]
            elif e.kind == "exit_scope":
                for key, line in pending.items():
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=line,
                        message=f"set_flag{key} at L{line} in scope {e.args} "
                                f"has no matching wait_flag before scope exit",
                        suggestion=f"add wait_flag{key} before scope exit"))
                pending = {}
        # Kernel-level (no scope) leftover sets at end of stream
        for key, line in pending.items():
            vs.append(Violation(
                rule_id="R1", severity=Severity.ERROR, line=line,
                message=f"set_flag{key} at L{line} has no matching wait_flag",
                suggestion=f"add wait_flag{key} or wrap in a scope"))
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
