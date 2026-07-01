"""Extract buffer/address info from ORIGINAL tilelang source via AST.

Used by R8/R9/R10 because the DSL strips alloc_* and annotate_address
(design constraint: DSL only carries flag/sync ops).

Limitations:
- Buffer names come from LHS of `name = T.alloc_*(...)`.
- Offsets in annotate_address are kept as-is: int if literal, str(expr) if symbolic.
  R8 (overlap) skips buffers with symbolic offsets.
- DataType(dtype).bits is not evaluated; offsets using it remain symbolic.
"""
import ast
from pathlib import Path

_ALLOC_SCOPES = {
    "alloc_ub": "ub",
    "alloc_L1": "L1",
    "alloc_L0C": "L0C",
    "alloc_L0A": "L0A",
    "alloc_L0B": "L0B",
}


def _resolve_offset(node: ast.AST):
    """Return int if literal, else ast.unparse(node) string."""
    try:
        return int(ast.literal_eval(node))
    except (ValueError, SyntaxError, TypeError):
        return ast.unparse(node)


def _walk_with_scope(node, current_scope, on_call):
    """Walk AST tracking T.Scope(...) context."""
    if isinstance(node, ast.With):
        for item in node.items:
            if (isinstance(item.context_expr, ast.Call)
                    and isinstance(item.context_expr.func, ast.Attribute)
                    and isinstance(item.context_expr.func.value, ast.Name)
                    and item.context_expr.func.value.id == "T"
                    and item.context_expr.func.attr == "Scope"):
                if item.context_expr.args and isinstance(item.context_expr.args[0], ast.Constant):
                    current_scope = item.context_expr.args[0].value
                    break
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        on_call(node.value, current_scope)
    for child in ast.iter_child_nodes(node):
        _walk_with_scope(child, current_scope, on_call)


def extract_address_info(orig_path: str) -> tuple[dict, dict]:
    """Return (buffers, address_map).

    buffers: {name: (hw_scope, shape, dtype)}
        hw_scope ∈ {"ub", "L1", "L0C", "L0A", "L0B"}
        shape: list of int/str (symbolic dims preserved as ast.unparse strings)
        dtype: str

    address_map: {code_scope: {buf_name: offset}}
        code_scope is "K" for kernel-level, or "C"/"V"/"M" when annotate_address
        appears inside a `with T.Scope("X"):` block.
    """
    tree = ast.parse(Path(orig_path).read_text())
    buffers = {}
    address_map = {}

    # First pass: collect alloc_* assignments
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        if not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not (isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "T"
                and call.func.attr in _ALLOC_SCOPES):
            continue
        name = node.targets[0].id
        hw_scope = _ALLOC_SCOPES[call.func.attr]
        # shape arg
        shape_arg = call.args[0] if call.args else ast.List(elts=[], ctx=ast.Load())
        if isinstance(shape_arg, ast.List):
            shape = [a.value if isinstance(a, ast.Constant) else ast.unparse(a) for a in shape_arg.elts]
        else:
            shape = [ast.unparse(shape_arg)]
        # dtype arg
        dtype = "unknown"
        if len(call.args) > 1 and isinstance(call.args[1], ast.Constant):
            dtype = str(call.args[1].value)
        buffers[name] = (hw_scope, shape, dtype)

    # Second pass: collect annotate_address, tracking T.Scope context
    def on_call(call: ast.Call, code_scope: str):
        if not (isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "T"
                and call.func.attr == "annotate_address"):
            return
        if not (call.args and isinstance(call.args[0], ast.Dict)):
            return
        mapping = {}
        for key, val in zip(call.args[0].keys, call.args[0].values):
            if isinstance(key, ast.Name):
                mapping[key.id] = _resolve_offset(val)
        address_map.setdefault(code_scope, {}).update(mapping)

    _walk_with_scope(tree, "K", on_call)
    return buffers, address_map
