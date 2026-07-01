"""Flag DSL builtins. Replace tilelang.T in agent-rewritten kernels.

Events carry iter_ctx: tuple of loop variable values. This lets rules analyze
each iteration independently (R1 strict per-iter, R2 cross-scope count check).
"""


class _State:
    def __init__(self):
        self.events = []          # list of (kind, args, scope, iter_ctx, line)
        self.scope_stack = []     # list[str]
        self.iter_stack = []      # list[int] — loop variable values
        self.buffers = {}         # name -> (scope, shape, dtype)
        self.address_map = {}     # code_scope -> {buf_name: offset}
        self.line = 0

    def __repr__(self):
        return f"_State(events={len(self.events)}, scope={self.scope_stack}, iter={self.iter_stack})"


_S = _State()


def _reset():
    _S.events.clear()
    _S.scope_stack.clear()
    _S.iter_stack.clear()
    _S.buffers.clear()
    _S.address_map.clear()
    _S.line = 0


def _cur_scope():
    return _S.scope_stack[-1] if _S.scope_stack else "K"


def _cur_iter_ctx():
    return tuple(_S.iter_stack)


def _record(kind, args):
    """Helper: append event with current scope/iter_ctx/line."""
    _S.events.append((kind, args, _cur_scope(), _cur_iter_ctx(), _S.line))


class _ScopeCtx:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        _S.scope_stack.append(self.name)
        _record("enter_scope", self.name)
        return self

    def __exit__(self, *exc):
        _record("exit_scope", self.name)
        _S.scope_stack.pop()


def SCOPE(name):
    return _ScopeCtx(name)


class _SerialIter:
    """Like range() but pushes the iter value to _S.iter_stack on each step.

    This lets rules distinguish events from different iterations — critical
    for ping-pong patterns (pid = i % 2) where same flag op produces different
    eid values per iter.
    """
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


# Aliases for tilelang's T.Pipelined / T.Parallel.
# Skeleton generator emits uppercased names (PIPELINED, PARALLEL), so we provide
# both casings.
def Pipelined(n, stop=None):
    """Alias for SERIAL — tilelang's pipelined loop."""
    return _SerialIter(n, stop)


PIPELINED = Pipelined


def Parallel(*args):
    """T.Parallel — multi-dim parallel loop. Treat as flattened serial iter."""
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
    _record("barrier_all", None)


def PIPE_BARRIER(pipe):
    _record("pipe_barrier", pipe)


def SYNC_ALL():
    _record("sync_all", None)
