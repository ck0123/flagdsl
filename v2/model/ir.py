"""IR: instructions (static, dispatched to units) and trace events (runtime)."""
from dataclasses import dataclass


@dataclass
class Instruction:
    """Static instruction in a unit's stream. Produced by DSL parser, consumed by actor."""
    kind: str             # "set_flag"/"wait_flag"/"set_cross_flag"/"wait_cross_flag"/"data_op"/"barrier_all"/"enter_scope"/"exit_scope"
    args: tuple           # kind-specific
    iter_ctx: tuple       # actual numeric iter values, e.g. (3,)
    line: int
    scope: str = ""       # "C"/"V"/"K"
    issue_order: int = -1 # source-order index; -1 means unordered/manual test


@dataclass
class TraceEvent:
    """Runtime event recorded during simulation."""
    core_id: int
    unit: str             # "MTE2"/"CUBE"/"VEC0"/...
    iter_ctx: tuple
    kind: str             # same as Instruction.kind
    args: tuple
    line: int
    clock: int            # logical clock when recorded


@dataclass
class Violation:
    rule_id: str
    severity: str         # "ERROR"/"WARN"/"INFO"
    line: int
    message: str
    suggestion: str = ""

    def __repr__(self):
        return f"[{self.severity}] {self.rule_id} L{self.line}: {self.message}"
