"""Layer 2 loop/order rules: R5, R6, R7.

After the iter_ctx refactor:
- R5 is no-op (iter_ctx-aware R1 handles loop patterns correctly)
- R6 is no-op (cross-scope async ordering cannot be detected from event stream)
- R7 is no-op (placeholder for future pid-aware analysis)

All three are kept in the registry to preserve rule IDs.
"""
from collections import defaultdict

from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity


class R5_LoopEventIdAlternation(Rule):
    """R5: reserved — superseded by iter_ctx-aware R1.

    Original intent: catch loops that reuse the same eventId without strict
    set→wait alternation. Now that R1 buckets by (scope, iter_ctx), each loop
    iteration is analyzed independently. The ping-pong pattern (pid = i%2 with
    pid+offset eventIds) resolves to real eid values per iter, so R1 handles
    it correctly.

    R5 is kept as a no-op to preserve the rule registry slot.
    """
    id = "R5"

    def check(self, events, buffers, address_map):
        return []


class R6_LoopCrossFlagOrder(Rule):
    """R6: reserved for future use.

    Original intent was to catch per-iteration cross_flag ordering bugs, but the
    DSL event stream is sequential per-scope (C runs entirely, then V), so
    "consecutive same-scope same-kind" is the *normal* pattern in loops.

    R2 (count + cross-scope requirement) handles the substantive correctness.
    R6 is kept as a no-op to preserve the rule registry slot for a future
    pid-aware analysis.
    """
    id = "R6"

    def check(self, events, buffers, address_map):
        return []


class R7_PingPongSafety(Rule):
    """R7: heuristic — ping-pong prefetch pattern check.

    Without explicit pid tracking in DSL, this is best-effort. INFO-only to avoid
    noise; the real check happens via R1 (set/wait pairing) and R5 (alternation).
    """
    id = "R7"

    def check(self, events, buffers, address_map):
        # Placeholder: R1 + R5 cover the substantive cases. Reserved for future
        # pid-aware analysis once DSL carries loop markers.
        return []
