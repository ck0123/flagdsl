"""Layer 4 style/suspicious-pattern rules: R11, R13."""
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity


class R11_ExcessiveBarrier(Rule):
    """R11: 3+ consecutive barrier_all calls — likely redundant."""
    id = "R11"
    THRESHOLD = 3

    def check(self, events, buffers, address_map):
        vs = []
        run = 0
        last_line = None
        for e in events:
            if e.kind == "barrier_all":
                run += 1
                last_line = e.line
            else:
                if run >= self.THRESHOLD:
                    vs.append(Violation(
                        rule_id="R11", severity=Severity.WARN, line=last_line,
                        message=f"{run} consecutive barrier_all calls — likely redundant",
                        suggestion="remove extras or insert computation between barriers"))
                run = 0
        if run >= self.THRESHOLD:
            vs.append(Violation(
                rule_id="R11", severity=Severity.WARN, line=last_line,
                message=f"{run} consecutive barrier_all calls at end of scope",
                suggestion="remove extras"))
        return vs


class R13_ScopeNesting(Rule):
    """R13: T.Scope is not re-entrant — cannot nest same scope inside itself."""
    id = "R13"

    def check(self, events, buffers, address_map):
        vs = []
        stack = []
        for e in events:
            if e.kind == "enter_scope":
                if e.args in stack:
                    vs.append(Violation(
                        rule_id="R13", severity=Severity.WARN, line=e.line,
                        message=f"scope {e.args} re-entered while already on stack: {stack}",
                        suggestion=f"{e.args} is not re-entrant; remove the nested with T.Scope({repr(e.args)})"))
                stack.append(e.args)
            elif e.kind == "exit_scope":
                if stack and stack[-1] == e.args:
                    stack.pop()
        return vs
