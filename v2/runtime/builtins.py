"""v2 builtins: same API surface as v0.1.0, but records Instructions for v2 simulator.

When the DSL file is exec'd, these builtins capture flag ops as Instruction
objects with current iter_ctx, then a runner dispatches them per-unit to the
async Simulator.

Notes:
- SCOPE/SERIAL/PIPELINED/PARALLEL push/pop iter stack so iter_ctx captures
  actual numeric values.
- SET_FLAG/WAIT_FLAG/SET_CROSS_FLAG/WAIT_CROSS_FLAG/BARRIER_ALL/PIPE_BARRIER/SYNC_ALL
  record Instructions.
- data_op (T.copy/T.gemm) is not captured here — fixtures use stripped `pass`
  placeholders, and v2 doesn't model data flow. Only flag ops matter.
"""


class _State:
    def __init__(self):
        self.instructions = []      # list[Instruction]
        self.scope_stack = []       # list[str]
        self.iter_stack = []        # list[int]
        self.line = 0


_S = _State()


def _reset():
    _S.instructions.clear()
    _S.scope_stack.clear()
    _S.iter_stack.clear()
    _S.line = 0


def _cur_scope() -> str:
    return _S.scope_stack[-1] if _S.scope_stack else "K"


def _cur_iter_ctx() -> tuple:
    return tuple(_S.iter_stack)


def _record(kind: str, args: tuple):
    """Append an Instruction with current scope/iter_ctx/line."""
    from ..model.ir import Instruction
    _S.instructions.append(Instruction(
        kind=kind, args=args, iter_ctx=_cur_iter_ctx(),
        line=_S.line, scope=_cur_scope(),
        issue_order=len(_S.instructions),
    ))


def _set_line(n: int):
    _S.line = n


class _ScopeCtx:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        _S.scope_stack.append(self.name)
        _record("enter_scope", (self.name,))
        return self

    def __exit__(self, *exc):
        _record("exit_scope", (self.name,))
        _S.scope_stack.pop()


def SCOPE(name: str):
    return _ScopeCtx(name)


class _SerialIter:
    """Like range() but pushes iter value to _S.iter_stack on each step."""
    def __init__(self, n, stop=None):
        if stop is None:
            self.start, self.stop = 0, int(n)
        else:
            self.start, self.stop = int(n), int(stop)

    def __iter__(self):
        i = self.start
        while i < self.stop:
            _S.iter_stack.append(i)
            try:
                yield i
            finally:
                _S.iter_stack.pop()
            i += 1


def SERIAL(n, stop=None):
    return _SerialIter(n, stop)


def Pipelined(n, stop=None):
    return _SerialIter(n, stop)


PIPELINED = Pipelined


def Parallel(*args):
    if len(args) == 1:
        return _SerialIter(args[0])
    elif len(args) == 2:
        return _SerialIter(args[0] * args[1])
    else:
        n = 1
        for a in args:
            n *= int(a)
        return _SerialIter(n)


PARALLEL = Parallel


def CEILDIV(a, b):
    return -(-int(a) // int(b))


def IF_THEN_ELSE(cond, t, f):
    return t if cond else f


def SET_FLAG(src, dst, eid):
    _record("set_flag", (src, dst, eid))


def WAIT_FLAG(src, dst, eid):
    _record("wait_flag", (src, dst, eid))


def SET_CROSS_FLAG(pipe, flag, mode=2):
    _record("set_cross_flag", (pipe, flag, mode))


def WAIT_CROSS_FLAG(flag, pipe=""):
    _record("wait_cross_flag", (flag, pipe))


def BARRIER_ALL():
    _record("barrier_all", ())


def PIPE_BARRIER(pipe):
    _record("pipe_barrier", (pipe,))


def SYNC_ALL():
    _record("sync_all", ())
