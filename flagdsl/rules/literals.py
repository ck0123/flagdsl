"""Layer 1 literal-validation rules: R3 (pipe name), R4 (eventId range)."""
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity

VALID_PIPES = {"fix", "mte1", "mte2", "mte3", "m", "v", "s"}


def _levenshtein(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 3:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _suggest_typo(pipe: str) -> str:
    for valid in VALID_PIPES:
        if _levenshtein(pipe.lower(), valid) == 1:
            return f"did you mean '{valid}'?"
    return "check tilelang docs"


class R3_PipeLiteral(Rule):
    """R3: pipe names must be in {fix, mte1, mte2, mte3, m, v, s}.
    Case-insensitive (tilelang uppercases internally)."""
    id = "R3"

    def check(self, events, buffers, address_map):
        vs = []
        for e in events:
            if e.kind in ("set_flag", "wait_flag"):
                src, dst, _ = e.args
                for pipe in (src, dst):
                    if pipe.lower() not in VALID_PIPES:
                        vs.append(Violation(
                            rule_id="R3", severity=Severity.WARN, line=e.line,
                            message=f"pipe '{pipe}' not in valid set {sorted(VALID_PIPES)}",
                            suggestion=_suggest_typo(pipe)))
            elif e.kind == "set_cross_flag":
                pipe = e.args[0]
                if pipe.lower() not in VALID_PIPES:
                    vs.append(Violation(
                        rule_id="R3", severity=Severity.WARN, line=e.line,
                        message=f"cross_flag pipe '{pipe}' not in valid set",
                        suggestion=_suggest_typo(pipe)))
        return vs


class R4_EventIdRange(Rule):
    """R4: hardware eventId must be in [0, 31]. Some platforms restrict to [0, 15]."""
    id = "R4"
    MAX_EID = 31

    def check(self, events, buffers, address_map):
        vs = []
        for e in events:
            if e.kind in ("set_flag", "wait_flag"):
                eid = e.args[2]
                if isinstance(eid, int) and not (0 <= eid <= self.MAX_EID):
                    vs.append(Violation(
                        rule_id="R4", severity=Severity.WARN, line=e.line,
                        message=f"eventId {eid} out of hardware range [0, {self.MAX_EID}]",
                        suggestion="check chip docs; some platforms allow 0-15 only"))
            elif e.kind in ("set_cross_flag", "wait_cross_flag"):
                eid = e.args[0] if e.kind == "wait_cross_flag" else e.args[1]
                if isinstance(eid, int) and not (0 <= eid <= self.MAX_EID):
                    vs.append(Violation(
                        rule_id="R4", severity=Severity.WARN, line=e.line,
                        message=f"cross eventId {eid} out of range [0, {self.MAX_EID}]",
                        suggestion=""))
        return vs
