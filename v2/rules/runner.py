"""Run rules over trace + static instructions. Public API: run_rules(...)."""
from . import ALL_RULES


def run_rules(trace, sim=None, arch=None, instructions=None,
              flat_instructions=None, rules=None):
    """Run all rules. Returns list[Violation].

    Args:
        trace: list[TraceEvent] from simulator
        sim: Simulator instance (for actor inspection)
        arch: ArchConfig
        instructions: ORIGINAL (pre-filter) instruction list — for rules
            that check source-level count (e.g. R12 intra flag)
        flat_instructions: POST-FILTER (per-unit dispatched) instruction list —
            for rules that check multi-VEC broadcast count (e.g. R2 cross flag)
        rules: optional rule list override
    """
    if rules is None:
        rules = ALL_RULES
    vs = []
    for rule in rules:
        vs.extend(rule.check(trace=trace, sim=sim, arch=arch,
                             instructions=instructions,
                             flat_instructions=flat_instructions))
    return sorted(vs, key=lambda v: (v.line, v.rule_id))
