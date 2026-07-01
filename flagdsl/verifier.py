"""Verify agent-rewritten .flagdsl.py preserves every flag op from original 1:1.

Approach: signature-based bag matching with **expression normalization**.

For each flag call (orig or dsl), compute a canonical signature tuple:
    (builtin_name, *normalized_arg_reprs, **sorted_normalized_kwargs)

Normalization handles commutative ops (Add, Mult) by sorting operands, so
`pid + 2` and `2 + pid` produce the same signature.
"""
import ast
from collections import Counter
from pathlib import Path

# tilelang attr name -> DSL builtin name (uppercase).
# Only critical flag ops are strictly verified. barrier/sync are excluded —
# they're low-risk (perf-only) and tedious to count exactly in hand-written DSL.
STRICT_FLAG_OPS_MAP = {
    "set_flag": "SET_FLAG",
    "wait_flag": "WAIT_FLAG",
    "set_cross_flag": "SET_CROSS_FLAG",
    "wait_cross_flag": "WAIT_CROSS_FLAG",
}
DSL_NAMES = set(STRICT_FLAG_OPS_MAP.values())


_COMMUTATIVE_OPS = (ast.Add, ast.Mult, ast.BitOr, ast.BitAnd, ast.BitXor)


def _flatten_binop(node: ast.BinOp) -> list:
    """Flatten nested same-op BinOps into operand list.
    `(a + b) + c` → [a, b, c] (when op is Add).
    """
    operands = []
    if isinstance(node.left, ast.BinOp) and type(node.left.op) is type(node.op):
        operands.extend(_flatten_binop(node.left))
    else:
        operands.append(node.left)
    if isinstance(node.right, ast.BinOp) and type(node.right.op) is type(node.op):
        operands.extend(_flatten_binop(node.right))
    else:
        operands.append(node.right)
    return operands


class _Normalizer(ast.NodeTransformer):
    """Normalize expression AST for canonical comparison.

    - Commutative BinOps: flatten chained ops, sort operands by ast.dump.
      So `pid + 2`, `2 + pid`, `(pid + 1) + 1` all normalize.
    """

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, _COMMUTATIVE_OPS):
            operands = _flatten_binop(node)
            operands.sort(key=ast.dump)
            # Rebuild left-associative chain
            result = operands[0]
            for opr in operands[1:]:
                result = ast.BinOp(left=result, op=node.op, right=opr)
            return result
        return node


def _normalize_expr(node: ast.AST) -> ast.AST:
    """Return a normalized copy of `node`."""
    return _Normalizer().visit(_clone(node))


def _clone(node: ast.AST) -> ast.AST:
    """Deep copy an AST node."""
    import copy
    return copy.deepcopy(node)


def _repr(node: ast.AST) -> str:
    """Canonical string representation of an expression."""
    normalized = _normalize_expr(node)
    return ast.unparse(normalized)


def _signature(call_node: ast.Call, name: str) -> tuple:
    """Canonical signature: (name, *normalized_arg_reprs, sorted (k=v) strings)."""
    args = tuple(_repr(a) for a in call_node.args)
    kwargs = tuple(sorted(f"{kw.arg}={_repr(kw.value)}" for kw in call_node.keywords))
    return (name,) + args + kwargs


def _collect_signatures(tree, is_orig: bool) -> Counter:
    """Return Counter of STRICT flag op signatures. barrier/sync excluded."""
    sigs = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if is_orig:
            if (isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "T"
                    and node.func.attr in STRICT_FLAG_OPS_MAP):
                sigs[_signature(node, STRICT_FLAG_OPS_MAP[node.func.attr])] += 1
        else:
            if isinstance(node.func, ast.Name) and node.func.id in DSL_NAMES:
                sigs[_signature(node, node.func.id)] += 1
    return sigs


def _check_residual_T(tree) -> list:
    """Any T.<attr> in DSL is an error — agent must rewrite all T. references."""
    errs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "T":
                errs.append(
                    f"L{node.lineno}: residual T.{node.attr} in DSL — agent must rewrite or strip to pass"
                )
    return errs


def verify(orig_path: str, dsl_path: str) -> list:
    """Return list of error strings. Empty list = verification passed."""
    orig_tree = ast.parse(Path(orig_path).read_text())
    dsl_tree = ast.parse(Path(dsl_path).read_text())

    errors = list(_check_residual_T(dsl_tree))

    orig_sigs = _collect_signatures(orig_tree, is_orig=True)
    dsl_sigs = _collect_signatures(dsl_tree, is_orig=False)

    all_keys = set(orig_sigs) | set(dsl_sigs)
    for sig in all_keys:
        o_count = orig_sigs.get(sig, 0)
        d_count = dsl_sigs.get(sig, 0)
        if o_count == d_count:
            continue
        name = sig[0]
        if o_count > d_count:
            errors.append(
                f"signature {sig}: original has {o_count} occurrence(s) but DSL has only {d_count} — "
                f"agent dropped or altered {o_count - d_count} {name}(...) call(s)"
            )
        else:
            errors.append(
                f"signature {sig}: DSL has {d_count} occurrence(s) but original has only {o_count} — "
                f"agent invented {d_count - o_count} extra {name}(...) call(s)"
            )
    return errors
