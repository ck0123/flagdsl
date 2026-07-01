from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity


class DummyRule(Rule):
    id = "RX"
    def check(self, events, buffers, address_map):
        return [Violation(rule_id="RX", severity=Severity.WARN, line=1, message="dummy")]


def test_rule_subclass_works():
    r = DummyRule()
    vs = r.check([], {}, {})
    assert len(vs) == 1
    assert vs[0].rule_id == "RX"


def test_rule_has_id():
    assert DummyRule.id == "RX"
