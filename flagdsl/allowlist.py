"""YAML-based allowlist for known false positives or special patterns.

Format:
    - file: <basename>
      rules: [R1, R8]
      reason: "explanation"

Usage in api.check():
    from flagdsl.allowlist import load_allowlist, apply_allowlist
    al = load_allowlist("allowlist.yaml")
    result = check(orig, dsl)
    result.violations = apply_allowlist(result.violations, dsl_path, al)
"""
import re
from pathlib import Path
from flagdsl.ir import Violation, Severity


def _parse_yaml_simple(text: str) -> list:
    """Minimal YAML parser for the simple allowlist format.
    Avoids pyyaml dependency. Supports:
        - file: <name>
          rules: [R1, R2]
          reason: "..."
    """
    entries = []
    current = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        # Top-level list item starts with "- "
        if line.startswith("- "):
            if current:
                entries.append(current)
            current = {}
            line = line[2:].strip()
        else:
            # Sub-key of current entry — strip leading whitespace
            line = line.lstrip()
        # Parse key: value
        m = re.match(r'^(\w+):\s*(.*)$', line)
        if m and current is not None:
            key, value = m.group(1), m.group(2).strip()
            if value.startswith("[") and value.endswith("]"):
                items = [x.strip().strip("'\"") for x in value[1:-1].split(",") if x.strip()]
                current[key] = items
            elif value.startswith('"') and value.endswith('"'):
                current[key] = value[1:-1]
            elif value.startswith("'") and value.endswith("'"):
                current[key] = value[1:-1]
            else:
                current[key] = value
    if current:
        entries.append(current)
    return entries


def load_allowlist(path: str) -> list:
    """Load allowlist YAML. Returns list of dicts. Empty list if file missing."""
    p = Path(path)
    if not p.exists():
        return []
    return _parse_yaml_simple(p.read_text())


def apply_allowlist(violations: list, file_path: str, allowlist: list) -> list:
    """Downgrade violations matching allowlist entries.

    Args:
        violations: list of Violation
        file_path: path to DSL file (matched by basename)
        allowlist: list of dicts from load_allowlist

    Returns: filtered list with allowlisted rules downgraded to INFO.
    """
    basename = Path(file_path).name
    matching = [e for e in allowlist if e.get("file") == basename]
    if not matching:
        return list(violations)

    allowed_rules = set()
    for e in matching:
        allowed_rules.update(e.get("rules", []))

    result = []
    for v in violations:
        if v.rule_id in allowed_rules:
            # Downgrade to INFO
            result.append(Violation(
                rule_id=v.rule_id,
                severity=Severity.INFO,
                line=v.line,
                message=f"[allowlisted] {v.message}",
                suggestion=v.suggestion,
            ))
        else:
            result.append(v)
    return result
