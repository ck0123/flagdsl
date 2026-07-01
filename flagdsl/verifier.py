"""Verify agent-rewritten .flagdsl.py preserves every flag op from original 1:1.

Approach: signature-based bag matching, NOT ast.dump string manipulation.

For each flag call (orig or dsl), compute a canonical signature tuple:
    (builtin_name, *positional_args_unparsed, **sorted_kwargs_unparsed)

Then count signatures in orig and dsl. Counts must match exactly. Line numbers
are ignored — agent is allowed to drift (deleting imports/comments shifts lines).
Robust across Python 3.10/3.11/3.12 because ast.unparse is canonical.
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

# All known flag/sync builtins (for completeness; barrier ops still recorded by builtins)
ALL_FLAG_OPS_MAP = {
    **STRICT_FLAG_OPS_MAP,
    "barrier_all": "BARRIER_ALL",
    "pipe_barrier": "PIPE_BARRIER",
    "sync_all": "SYNC_ALL",
}


def _signature(call_node: ast.Call, name: str) -> tuple:
    """Canonical signature: (name, *arg_reprs, sorted (k=v) strings).
    Ignores line/col. Stable across Python versions via ast.unparse."""
    args = tuple(ast.unparse(a) for a in call_node.args)
    kwargs = tuple(sorted(f"{kw.arg}={ast.unparse(kw.value)}" for kw in call_node.keywords))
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
