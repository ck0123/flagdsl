"""Auto-generate a flagDSL skeleton from a tilelang kernel.

Strategy: AST-walk the original tilelang source, emit a .flagdsl.py that:
- Replaces T.set_flag/wait_flag/set_cross_flag/wait_cross_flag with uppercase builtins
- Replaces T.barrier_all/pipe_barrier/sync_all with uppercase builtins
- Replaces T.Scope("X") with SCOPE("X")
- Replaces T.serial/Pipelined/Parallel with SERIAL/Pipelined/Parallel
- Replaces T.ceildiv/if_then_else with CEILDIV/IF_THEN_ELSE
- Strips T.copy/gemm_v0/tile.*/reduce_* etc. to `pass`
- Strips T.alloc_*/T.annotate_address
- Strips imports, decorators, type annotations, torch.*, if __name__ == "__main__"
- Preserves scalar assignments (pid = i % 2), if/else, for loops

Output is a draft — human/agent must review and add literal values for kernel
parameters (M, N, K, etc.) at the top.

Usage:
    python scripts/dsl_skeleton.py <kernel.py> > <kernel.flagdsl.py>
"""
import ast
import sys


def _is_T_call(node, attr_names=None):
    """Check if node is T.<attr>(...) where attr in attr_names (or any if None)."""
    if not isinstance(node, ast.Call):
        return False
    if not (isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "T"):
        return False
    if attr_names is None:
        return True
    return node.func.attr in attr_names


FLAG_OPS = {"set_flag", "wait_flag", "set_cross_flag", "wait_cross_flag"}
SYNC_OPS = {"barrier_all", "pipe_barrier", "sync_all"}
CONTROL_FLOW = {"Scope", "serial", "Pipelined", "Parallel", "ceildiv", "if_then_else",
                "Kernel", "prim_func"}
STRIP_OPS = {"copy", "gemm_v0", "alloc_ub", "alloc_L1", "alloc_L0C", "alloc_L0A",
             "alloc_L0B", "alloc_shared", "annotate_address", "fill", "has_let_value",
             "get_let_value", "reduce_max", "reduce_min", "reduce_sum", "reduce_abssum",
             "reduce_absmax", "cast", "symbolic", "float32", "int32", "bool", "min",
             "max", "floordiv"}
# T.<attr> that should be rewritten to native/builtin (not stripped to pass)
REWRITE_OPS = {"ceildiv": "CEILDIV", "if_then_else": "IF_THEN_ELSE"}


class DSLEmitter(ast.NodeVisitor):
    def __init__(self):
        self.lines = []
        self.indent = 0
        # Track function nesting to handle nested @T.prim_func.
        # When a decorated function is nested (e.g. moe_token_permute inside
        # _build inside _build_fused_permute_kernel), we cannot just call it
        # directly — we must invoke the outermost wrapper.
        # func_stack: list of (name, has_decorators, indent_at_def)
        self.func_stack = []
        # pending_invocations: list of strings to emit at end of module
        # (one per top-level decorated function)
        self.pending_invocations = []

    def emit(self, text):
        self.lines.append("    " * self.indent + text)

    def visit_Module(self, node):
        # Always start with the standard imports (os/sys kept for path manipulation)
        self.emit("from flagdsl.builtins import *")
        self.emit("import os")
        self.emit("import sys")
        self.emit("")
        for stmt in node.body:
            self.visit(stmt)
        # Emit deferred invocations for top-level decorated functions
        if self.pending_invocations:
            self.emit("")
            self.emit("# Auto-invoke decorated functions to trigger flag recording")
            for inv in self.pending_invocations:
                self.emit(inv)

    def visit_Import(self, node):
        pass  # strip

    def visit_ImportFrom(self, node):
        pass  # strip

    def visit_Expr(self, node):
        # Expression statement — usually a docstring or a bare T.xxx() call
        if isinstance(node.value, ast.Constant):
            return  # strip docstrings
        if isinstance(node.value, ast.Call):
            call = node.value
            # If it's T.<flag/sync>, emit the builtin. Otherwise (print, etc.),
            # emit `pass` to keep block non-empty — UNLESS the call is a stripped
            # T.xxx op (already accounted for elsewhere).
            if (isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "T"):
                attr = call.func.attr
                if attr in FLAG_OPS or attr in SYNC_OPS:
                    self._emit_call(call)
                # else: stripped silently (don't emit pass here — caller handles empty)
                return
            else:
                self.emit(f"pass  # stripped: {ast.unparse(call)[:60]}")
        # Other exprs (NamedExpr etc.) stripped

    def visit_Assign(self, node):
        # Keep scalar assignments; strip if RHS is T.alloc_*/T.symbolic/etc.
        if _is_T_call(node.value, STRIP_OPS | {"alloc_ub", "alloc_L1", "symbolic", "cast"}):
            return
        # Strip assignments that reference tilelang/torch/etc. — emit placeholder
        # `1` (not 0 — avoid ZeroDivisionError downstream).
        src = ast.unparse(node.value)
        if "tilelang" in src or "torch" in src or "argparse" in src:
            targets_repr = ", ".join(ast.unparse(t) for t in node.targets)
            self.emit(f"{targets_repr} = 1  # placeholder (orig used stripped module)")
            return
        # Strip if RHS contains T.<strip_op> subexpression (e.g. T.symbolic)
        if self._contains_strip_call(node.value):
            targets_repr = ", ".join(ast.unparse(t) for t in node.targets)
            self.emit(f"{targets_repr} = 1  # placeholder (orig used T.<strip>)")
            return
        targets_repr = ", ".join(ast.unparse(t) for t in node.targets)
        self.emit(f"{targets_repr} = {self._unparse_expr(node.value)}")

    def _contains_strip_call(self, node):
        """True if node contains T.<strip_op>(...) anywhere."""
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "T"
                    and sub.func.attr in STRIP_OPS):
                return True
        return False

    def visit_AugAssign(self, node):
        self.emit(f"{ast.unparse(node.target)} {ast.dump(node.op)[6:-6]}= {self._unparse_expr(node.value)}")

    def visit_AnnAssign(self, node):
        # Strip type annotations from function signatures
        if node.value is not None:
            self.emit(f"{ast.unparse(node.target)} = {self._unparse_expr(node.value)}")

    def _visit_block(self, body):
        """Visit a list of statements, emit 'pass' if nothing was emitted."""
        before = len(self.lines)
        for s in body:
            self.visit(s)
        if len(self.lines) == before:
            self.emit("pass")

    def visit_If(self, node):
        # Strip `if __name__ == "__main__":` blocks
        if (isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "__name__"):
            return
        self.emit(f"if {self._unparse_expr(node.test)}:")
        self.indent += 1
        self._visit_block(node.body)
        self.indent -= 1
        if node.orelse:
            self.emit("else:")
            self.indent += 1
            self._visit_block(node.orelse)
            self.indent -= 1

    def visit_For(self, node):
        # Transform T.serial/Pipelined/Parallel → SERIAL/Pipelined/Parallel
        if _is_T_call(node.iter, {"serial", "Pipelined", "Parallel"}):
            call = node.iter
            args_repr = ", ".join(self._unparse_expr(a) for a in call.args)
            builtin = call.func.attr  # "serial" or "Pipelined"
            self.emit(f"for {ast.unparse(node.target)} in {builtin.upper()}({args_repr}):")
        elif isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range":
            # Native range() — keep as-is (Python native, no iter_ctx tracking)
            self.emit(f"for {ast.unparse(node.target)} in {ast.unparse(node.iter)}:")
        else:
            # T.Parallel multi-dim or other — fallback
            self.emit(f"for {ast.unparse(node.target)} in {self._unparse_expr(node.iter)}:")
        self.indent += 1
        self._visit_block(node.body)
        self.indent -= 1

    def visit_With(self, node):
        # Handle T.Scope(...) and T.Kernel(...)
        for item in node.items:
            ctx = item.context_expr
            if _is_T_call(ctx, {"Scope"}):
                scope_arg = ast.unparse(ctx.args[0]) if ctx.args else '""'
                self.emit(f"with SCOPE({scope_arg}):")
                self.indent += 1
                self._visit_block(node.body)
                self.indent -= 1
                return
            elif _is_T_call(ctx, {"Kernel"}):
                # Strip with T.Kernel, replace with cid, vid = 0, 0
                self.emit("cid, vid = 0, 0")
                self._visit_block(node.body)
                return
        # Other with blocks: strip

    def _has_decoration(self, node):
        """True if function has @T.prim_func, @T.macro, @tilelang.jit, etc."""
        for d in node.decorator_list:
            if isinstance(d, ast.Attribute):
                if d.attr in {"prim_func", "macro"}:
                    return True
            elif isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute):
                if d.func.attr in {"prim_func", "macro", "jit"}:
                    return True
            elif isinstance(d, ast.Name) and d.id in {"jit"}:
                return True
            elif isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "jit":
                return True
        return False

    def visit_FunctionDef(self, node):
        # Strip decorators, drop type annotations.
        is_decorated = self._has_decoration(node)
        is_top_level = not self.func_stack

        # Strip argument annotations
        args_list = [a.arg for a in node.args.args]
        args_repr = ", ".join(args_list)
        self.emit(f"def {node.name}({args_repr}):")

        self.indent += 1
        # Push onto func_stack so nested functions know their parent context
        self.func_stack.append((node.name, is_decorated))
        self._visit_block(node.body)

        # After visiting body, check if any *direct child* function in the body
        # is decorated. If so, emit a try-call to it at the end of THIS function's
        # body so when this function is invoked, the decorated child runs too.
        # This handles nested @T.prim_func / @tilelang.jit patterns.
        direct_children_decorated = []
        for sub in node.body:
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and self._has_decoration(sub):
                direct_children_decorated.append(sub)

        for child in direct_children_decorated:
            n_args = len(child.args.args)
            n_defaults = len(child.args.defaults)
            n_required = max(0, n_args - n_defaults)
            placeholders = ", ".join(["1"] * n_required)
            self.emit(f"try: {child.name}({placeholders})  # invoke direct decorated child")
            self.emit("except Exception: pass  # tolerate scope/arg mismatches")

        self.func_stack.pop()
        self.indent -= 1

        # Top-level scheduling (deferred to module end):
        # 1. Top-level decorated function → invoke directly
        # 2. Top-level non-decorated function containing nested decorated → invoke
        #    the wrapper to trigger the chain
        if is_top_level:
            should_invoke = False
            if is_decorated:
                should_invoke = True
            else:
                # Check if any descendant function in body is decorated
                for sub in ast.walk(node):
                    if sub is node:
                        continue
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and self._has_decoration(sub):
                        should_invoke = True
                        break
            if should_invoke:
                n_args = len(node.args.args)
                n_defaults = len(node.args.defaults)
                n_required = max(0, n_args - n_defaults)
                placeholders = ", ".join(["1"] * n_required)
                label = "decorated, top-level" if is_decorated else "contains nested decorated"
                self.pending_invocations.append(
                    f"try: {node.name}({placeholders})  # auto-invoke ({label})"
                )
                self.pending_invocations.append("except Exception: pass  # tolerate placeholder arg mismatches")

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node):
        pass  # strip classes

    def visit_Return(self, node):
        # Strip return statements (we invoke prim_func directly)
        pass

    def visit_Pass(self, node):
        self.emit("pass")

    def _emit_call(self, call):
        if not isinstance(call.func, ast.Attribute):
            return
        attr = call.func.attr
        if attr in FLAG_OPS:
            args_repr = ", ".join(self._unparse_expr(a) for a in call.args)
            self.emit(f"{attr.upper()}({args_repr})")
        elif attr in SYNC_OPS:
            args_repr = ", ".join(self._unparse_expr(a) for a in call.args)
            if args_repr:
                self.emit(f"{attr.upper()}({args_repr})")
            else:
                self.emit(f"{attr.upper()}()")
        elif attr in REWRITE_OPS:
            self.emit(self._unparse_expr(call))
        else:
            # Unknown T.xxx — silently strip (will be `pass` if block becomes empty)
            pass

    def _unparse_expr(self, node):
        """Convert expression to DSL form via tree transformation.

        T.ceildiv → CEILDIV, T.if_then_else → IF_THEN_ELSE, T.min/max → native.
        Any other T.<attr> → 0 placeholder.
        """
        import copy
        tree = copy.deepcopy(node)

        class Rewriter(ast.NodeTransformer):
            def __init__(self):
                self.had_unknown_T = False

            def visit_Call(self, n):
                self.generic_visit(n)
                if (isinstance(n.func, ast.Attribute)
                        and isinstance(n.func.value, ast.Name)
                        and n.func.value.id == "T"):
                    attr = n.func.attr
                    if attr == "ceildiv":
                        return ast.Call(func=ast.Name(id="CEILDIV", ctx=ast.Load()), args=n.args, keywords=[])
                    if attr == "if_then_else":
                        return ast.Call(func=ast.Name(id="IF_THEN_ELSE", ctx=ast.Load()), args=n.args, keywords=[])
                    if attr in {"min", "max"}:
                        return n  # native Python builtins
                    # Anything else: replace with 0
                    self.had_unknown_T = True
                    return ast.Constant(value=0)
                return n

        rewriter = Rewriter()
        new_tree = rewriter.visit(tree)
        return ast.unparse(new_tree)


def generate(orig_path: str) -> str:
    src = open(orig_path).read()
    tree = ast.parse(src)
    emitter = DSLEmitter()
    emitter.visit(tree)
    return "\n".join(emitter.lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: dsl_skeleton.py <kernel.py>", file=sys.stderr)
        sys.exit(2)
    print(generate(sys.argv[1]))
