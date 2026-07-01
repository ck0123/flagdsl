"""Layer 3 address/resource rules: R8, R9, R10.

These read buffers/address_map which the address_reader populates from orig
(DSL strips alloc/annotate_address by design).
"""
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity

DTYPE_BITS = {
    "float16": 16, "float32": 32, "bfloat16": 16,
    "int8": 8, "int16": 16, "int32": 32, "int4": 4,
    "uint8": 8, "uint16": 16, "uint32": 32,
    "e4m3_float8": 8, "e5m2_float8": 8,
}

SCOPE_CAPACITY = {
    "ub": 256 * 1024,    # AIV UB: 256KB
    "L1": 1024 * 1024,   # 1MB
    "L0C": 64 * 1024,    # 64KB
    "L0A": 64 * 1024,
    "L0B": 64 * 1024,
}


def _size_bytes(shape, dtype) -> int | None:
    """Return byte size if all dims are ints, else None (symbolic — skip)."""
    bits = DTYPE_BITS.get(dtype)
    if bits is None:
        return None
    n = 1
    for s in shape:
        if not isinstance(s, int):
            return None
        n *= s
    return n * bits // 8


class R8_AnnotateNoOverlap(Rule):
    """R8: within a scope, no two annotated buffers' [offset, offset+size) ranges overlap."""
    id = "R8"

    def check(self, events, buffers, address_map):
        vs = []
        for scope, mapping in address_map.items():
            intervals = []
            for name, offset in mapping.items():
                if name not in buffers:
                    continue
                if not isinstance(offset, int):
                    continue  # symbolic offset — skip
                _, shape, dtype = buffers[name]
                size = _size_bytes(shape, dtype)
                if size is None:
                    continue  # symbolic shape — skip
                intervals.append((offset, offset + size, name, scope))
            intervals.sort()
            for i in range(1, len(intervals)):
                prev_start, prev_end, prev_name, _ = intervals[i - 1]
                cur_start, cur_end, cur_name, _ = intervals[i]
                if cur_start < prev_end:
                    vs.append(Violation(
                        rule_id="R8", severity=Severity.ERROR, line=0,
                        message=f"annotate_address overlap in scope {scope}: "
                                f"{prev_name}[{prev_start},{prev_end}) vs {cur_name}[{cur_start},{cur_end})",
                        suggestion="increase offset or shrink buffer"))
        return vs


class R9_AnnotateComplete(Rule):
    """R9: within a hardware scope (ub/L1/L0C/...), either all or no buffers are
    annotated — mixed is suspect.

    The scope field on buffers (`ub`, `L1`, etc.) is the hardware scope.
    The scope field on address_map (`C`, `V`, `K`) is the *code scope*.
    We group by hardware scope across all code scopes.
    """
    id = "R9"

    def check(self, events, buffers, address_map):
        # Flatten all annotated buffer names across code scopes
        annotated_names = set()
        for code_scope_mapping in address_map.values():
            annotated_names.update(code_scope_mapping.keys())

        # Group buffers by hardware scope (ub/L1/...)
        by_hw_scope = {}  # hw_scope -> list of (name, is_annotated)
        for name, (hw_scope, _, _) in buffers.items():
            by_hw_scope.setdefault(hw_scope, []).append((name, name in annotated_names))

        vs = []
        for hw_scope, items in by_hw_scope.items():
            names = [n for n, _ in items]
            ann_count = sum(1 for _, a in items if a)
            if 0 < ann_count < len(items):
                for name, annotated in items:
                    if not annotated:
                        vs.append(Violation(
                            rule_id="R9", severity=Severity.WARN, line=0,
                            message=f"buffer '{name}' (hw scope {hw_scope}) not in annotate_address "
                                    f"but other buffers in same hw scope are annotated",
                            suggestion="annotate all buffers in this hw scope, or none"))
        return vs


class R10_Capacity(Rule):
    """R10: total bytes per scope must not exceed hardware capacity."""
    id = "R10"

    def check(self, events, buffers, address_map):
        vs = []
        scope_total = {}
        for name, (scope, shape, dtype) in buffers.items():
            size = _size_bytes(shape, dtype)
            if size is None:
                continue
            scope_total[scope] = scope_total.get(scope, 0) + size
        for scope, total in scope_total.items():
            cap = SCOPE_CAPACITY.get(scope)
            if cap and total > cap:
                vs.append(Violation(
                    rule_id="R10", severity=Severity.WARN, line=0,
                    message=f"scope {scope} total {total} bytes exceeds capacity {cap} bytes",
                    suggestion="reduce buffer sizes or split across scopes"))
        return vs
