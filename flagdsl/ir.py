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
    kind: str
    args: Any  # tuple
    scope: str
    line: int

    @classmethod
    def from_tuple(cls, t):
        kind, args, scope, line = t
        return cls(kind=kind, args=tuple(args) if args is not None else None, scope=scope, line=line)

    def __str__(self):
        return f"L{self.line} [{self.scope}] {self.kind} {self.args or ''}".rstrip()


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
