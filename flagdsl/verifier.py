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

# tilelang attr name -> DSL builtin name (uppercase)
FLAG_OPS_MAP = {
    "set_flag": "SET_FLAG",
    "wait_flag": "WAIT_FLAG",
    "set_cross_flag": "SET_CROSS_FLAG",
    "wait_cross_flag": "WAIT_CROSS_FLAG",
    "barrier_all": "BARRIER_ALL",
    "pipe_barrier": "PIPE_BARRIER",
    "sync_all": "SYNC_ALL",
}
DSL_NAMES = set(FLAG_OPS_MAP.values())


def _signature(call_node: ast.Call, name: str) -> tuple:
    """Canonical signature: (name, *arg_reprs, sorted (k=v) strings).
    Ignores line/col. Stable across Python versions via ast.unparse."""
    args = tuple(ast.unparse(a) for a in call_node.args)
    kwargs = tuple(sorted(f"{kw.arg}={ast.unparse(kw.value)}" for kw in call_node.keywords))
    return (name,) + args + kwargs


def _collect_signatures(tree, is_orig: bool) -> Counter:
    """Return Counter of signatures for all flag ops in tree."""
    sigs = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if is_orig:
            # Looking for T.<flag_op>(...)
            if (isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "T"
                    and node.func.attr in FLAG_OPS_MAP):
                sigs[_signature(node, FLAG_OPS_MAP[node.func.attr])] += 1
        else:
            # Looking for SET_FLAG(...) etc. as bare Name calls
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
