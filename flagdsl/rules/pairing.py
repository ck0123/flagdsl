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
    """R2: set_cross_flag(eid) and wait_cross_flag(eid) must be in different scopes."""
    id = "R2"

    def check(self, events, buffers, address_map):
        pending = {}  # eid -> (line, scope)
        vs = []
        for e in events:
            if e.kind == "set_cross_flag":
                _, flag, _ = e.args
                if flag in pending and pending[flag][1] == e.scope:
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=e.line,
                        message=f"set_cross_flag({flag}) at L{e.line} in scope {e.scope} "
                                f"but already set at L{pending[flag][0]} in same scope",
                        suggestion="cross_flag must pair across C/V scopes"))
                pending[flag] = (e.line, e.scope)
            elif e.kind == "wait_cross_flag":
                flag = e.args[0]
                if flag not in pending:
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=e.line,
                        message=f"wait_cross_flag({flag}) at L{e.line} has no preceding set_cross_flag",
                        suggestion=f"add set_cross_flag(..., {flag}) in the other scope"))
                else:
                    set_line, set_scope = pending[flag]
                    if set_scope == e.scope:
                        vs.append(Violation(
                            rule_id="R2", severity=Severity.ERROR, line=e.line,
                            message=f"wait_cross_flag({flag}) at L{e.line} in scope {e.scope} "
                                    f"matches set at L{set_line} in same scope (must be cross-scope)",
                            suggestion="move set or wait to a different scope"))
                    del pending[flag]
        for flag, (line, scope) in pending.items():
            vs.append(Violation(
                rule_id="R2", severity=Severity.ERROR, line=line,
                message=f"set_cross_flag({flag}) at L{line} in scope {scope} has no matching wait_cross_flag",
                suggestion=f"add wait_cross_flag({flag}) in the other scope"))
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
