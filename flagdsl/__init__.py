"""npu-ast-flag-check public API.

Typical agent usage:

    from flagdsl import check
    result = check("kernel.py", "kernel.flagdsl.py")
    if not result.is_clean():
        for v in result.errors:
            print(v)
"""
from flagdsl.api import check, CheckResult
from flagdsl.ir import Violation, Severity, Event

__all__ = ["check", "CheckResult", "Violation", "Severity", "Event"]
