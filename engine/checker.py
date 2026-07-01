"""Internal orchestration. Public API is flagdsl.api.check() — do not call directly."""
from flagdsl.runner import run_dsl
from flagdsl.rules import ALL_RULES
from flagdsl.ir import Event, Violation


def run_rules(dsl_path: str, buffers: dict, address_map: dict, rules=None) -> list[Violation]:
    """Run rule engine against already-loaded events/buffers. Used by api.check()."""
    if rules is None:
        rules = ALL_RULES
    events, _, _ = run_dsl(dsl_path)
    typed_events = [Event.from_tuple(t) for t in events]
    vs = []
    for rule in rules:
        vs.extend(rule.check(typed_events, buffers, address_map))
    return sorted(vs)
