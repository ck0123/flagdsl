"""Layer 2 loop/order rules: R5, R6, R7.

These detect bugs in loops that reuse eventIds. Without explicit loop boundary
tracking in the DSL, all three are heuristic (WARN/INFO level).
"""
from collections import defaultdict

from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity


class R5_LoopEventIdAlternation(Rule):
    """R5: when (src,dst,eid) is reused within a scope, set/wait must strictly alternate.

    WARN, not ERROR. The event-stream heuristic cannot distinguish "iteration 0's
    wait before set" (legal in ping-pong prefetch patterns) from a real alternation
    bug. After regression, evaluate per-file: downgrade to INFO via allowlist if
    pattern is provably safe; upgrade specific patterns to ERROR if confirmed.
    """
    id = "R5"

    def check(self, events, buffers, address_map):
        vs = []
        scope_buckets = defaultdict(list)  # scope -> list of (kind, args, line)
        for e in events:
            if e.kind in ("set_flag", "wait_flag"):
                scope_buckets[e.scope].append((e.kind, e.args, e.line))

        for scope, ops in scope_buckets.items():
            key_seqs = defaultdict(list)
            for kind, args, line in ops:
                key_seqs[args].append((kind, line))
            for key, seq in key_seqs.items():
                if len(seq) < 2:
                    continue
                for i in range(1, len(seq)):
                    prev_kind, prev_line = seq[i - 1]
                    cur_kind, cur_line = seq[i]
                    if prev_kind == cur_kind:
                        vs.append(Violation(
                            rule_id="R5", severity=Severity.WARN, line=cur_line,
                            message=f"{cur_kind}{key} at L{cur_line} follows {prev_kind} at L{prev_line} "
                                    f"in scope {scope} (possible set→wait alternation violation; "
                                    f"may be legal ping-pong prefetch — verify against orig)",
                            suggestion="if this is a ping-pong prefetch pattern, add to allowlist; "
                                       "otherwise insert the missing wait or set before reusing the eventId"))
        return vs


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
