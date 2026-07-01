"""Public entry point. Single function: check()."""
from dataclasses import dataclass, field
from pathlib import Path

from flagdsl.ir import Violation, Severity
from flagdsl.verifier import verify
from flagdsl.runner import run_dsl
from flagdsl.address_reader import extract_address_info
from flagdsl.allowlist import load_allowlist, apply_allowlist
from flagdsl.rules import ALL_RULES
from engine.checker import run_rules


@dataclass
class CheckResult:
    violations: list[Violation] = field(default_factory=list)

    @property
    def errors(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == Severity.ERROR]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == Severity.WARN]

    @property
    def verifier_failures(self) -> list[Violation]:
        """Subset of errors caused by DSL parse/rewrite issues (agent must redo)."""
        return [v for v in self.violations if v.rule_id == "VERIFIER"]

    def is_clean(self) -> bool:
        """True if no ERROR-level violations (WARN/INFO allowed)."""
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "is_clean": self.is_clean(),
            "has_verifier_failure": bool(self.verifier_failures),
            "violations": [
                {
                    "rule_id": v.rule_id,
                    "severity": v.severity.name,
                    "line": v.line,
                    "message": v.message,
                    "suggestion": v.suggestion,
                }
                for v in self.violations
            ],
        }


def check(orig_path: str, dsl_path: str, rules=None, allowlist_path: str = None) -> CheckResult:
    """Verify agent rewrite, then run rules.

    Args:
        orig_path: path to original tilelang kernel
        dsl_path: path to agent-authored flagDSL
        rules: optional list of Rule instances (defaults to ALL_RULES)
        allowlist_path: optional path to YAML allowlist. If None, looks for
                       'allowlist.yaml' in CWD or repo root.

    Returns CheckResult. Never raises SyntaxError — DSL parse failures are
    captured as VERIFIER violations so agent can retry the rewrite.
    """
    # Parse + verify 1:1 mapping
    try:
        verify_errors = verify(orig_path, dsl_path)
    except SyntaxError as e:
        return CheckResult(violations=[Violation(
            rule_id="VERIFIER", severity=Severity.ERROR, line=e.lineno or 0,
            message=f"parse failed: {e.msg}",
            suggestion="agent must fix the syntax error before rules can run",
        )])

    if verify_errors:
        return CheckResult(violations=[
            Violation(rule_id="VERIFIER", severity=Severity.ERROR, line=0, message=e)
            for e in verify_errors
        ])

    # Address info from orig (R8/R9/R10); events from DSL
    try:
        orig_buffers, orig_address_map = extract_address_info(orig_path)
    except SyntaxError as e:
        return CheckResult(violations=[Violation(
            rule_id="VERIFIER", severity=Severity.ERROR, line=e.lineno or 0,
            message=f"orig parse failed: {e.msg}",
            suggestion="agent must fix the kernel source",
        )])

    try:
        _, dsl_buffers, dsl_address_map = run_dsl(dsl_path)
    except SyntaxError as e:
        return CheckResult(violations=[Violation(
            rule_id="VERIFIER", severity=Severity.ERROR, line=e.lineno or 0,
            message=f"DSL exec failed: {e.msg}",
            suggestion="agent must fix the DSL",
        )])

    buffers = orig_buffers if orig_buffers else dsl_buffers
    address_map = orig_address_map if orig_address_map else dsl_address_map

    violations = run_rules(dsl_path, buffers, address_map, rules=rules)

    # Apply allowlist if present
    if allowlist_path is None:
        # Try default locations
        for candidate in [Path("allowlist.yaml"), Path(__file__).parent.parent / "allowlist.yaml"]:
            if candidate.exists():
                allowlist_path = str(candidate)
                break
    if allowlist_path:
        al = load_allowlist(allowlist_path)
        if al:
            violations = apply_allowlist(violations, dsl_path, al)

    return CheckResult(violations=sorted(violations))
