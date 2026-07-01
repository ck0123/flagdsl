"""IR dataclasses: Event (recorded DSL op), Violation (rule finding)."""
from dataclasses import dataclass
from enum import IntEnum
from typing import Any


class Severity(IntEnum):
    INFO = 0
    WARN = 10
    ERROR = 20


@dataclass
class Event:
    """A recorded flag/sync operation.

    Fields:
        kind: operation type (set_flag, wait_flag, set_cross_flag, etc.)
        args: tuple of arguments (eid is real int value after eval, e.g. pid+2 → 2 or 3)
        scope: code scope ("C", "V", "M", or "K" for kernel-level)
        iter_ctx: tuple of loop variable values when this event was recorded.
                   Empty tuple = not inside any loop.
                   (1,) = inside one loop at iteration 1.
                   (1, 2) = nested loop, outer=1, inner=2.
        line: source line number
    """
    kind: str
    args: Any
    scope: str
    iter_ctx: tuple = ()
    line: int = 0

    @classmethod
    def from_tuple(cls, t):
        """Build Event from runner tuple. Supports both 4-tuple (legacy)
        and 5-tuple (with iter_ctx) formats."""
        if len(t) == 5:
            kind, args, scope, iter_ctx, line = t
        elif len(t) == 4:
            kind, args, scope, line = t
            iter_ctx = ()
        else:
            raise ValueError(f"unexpected tuple length {len(t)}: {t}")
        return cls(
            kind=kind,
            args=tuple(args) if args is not None else None,
            scope=scope,
            iter_ctx=tuple(iter_ctx) if iter_ctx else (),
            line=line,
        )

    def __str__(self):
        iter_repr = f" iter={self.iter_ctx}" if self.iter_ctx else ""
        return f"L{self.line} [{self.scope}{iter_repr}] {self.kind} {self.args or ''}".rstrip()


@dataclass
class Violation:
    rule_id: str
    severity: Severity
    line: int
    message: str
    suggestion: str = ""

    def __lt__(self, other):
        if not isinstance(other, Violation):
            return NotImplemented
        if self.severity != other.severity:
            return self.severity > other.severity  # higher severity first
        return self.line < other.line

    def __str__(self):
        sev = self.severity.name
        s = f"[{sev}] {self.rule_id} L{self.line}: {self.message}"
        if self.suggestion:
            s += f"\n        → {self.suggestion}"
        return s
