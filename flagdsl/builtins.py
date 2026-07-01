"""Flag DSL builtins. Replace tilelang.T in agent-rewritten kernels.

This module is imported by .flagdsl.py files. All flag/sync ops are recorded
into _S.events; everything else is a no-op (pass in DSL).
"""


class _State:
    def __init__(self):
        self.events = []          # list of (kind, args, scope, line)
        self.scope_stack = []     # list[str]
        self.buffers = {}         # name -> (scope, shape, dtype)
        self.address_map = {}     # scope -> {buf_name: offset}
        self.line = 0

    def __repr__(self):
        return f"_State(events={len(self.events)}, scope={self.scope_stack})"


_S = _State()


def _reset():
    _S.events.clear()
    _S.scope_stack.clear()
    _S.buffers.clear()
    _S.address_map.clear()
    _S.line = 0


def _cur_scope():
    return _S.scope_stack[-1] if _S.scope_stack else "K"


class _ScopeCtx:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        _S.scope_stack.append(self.name)
        _S.events.append(("enter_scope", self.name, _cur_scope(), _S.line))
        return self

    def __exit__(self, *exc):
        _S.events.append(("exit_scope", self.name, _cur_scope(), _S.line))
        _S.scope_stack.pop()


def SCOPE(name):
    return _ScopeCtx(name)


def SERIAL(n, stop=None):
    if stop is None:
        return range(int(n))
    return range(int(n), int(stop))


def CEILDIV(a, b):
    return -(-int(a) // int(b))


def IF_THEN_ELSE(cond, t, f):
    return t if cond else f


def SET_FLAG(src, dst, eid):
    _S.events.append(("set_flag", (src, dst, eid), _cur_scope(), _S.line))


def WAIT_FLAG(src, dst, eid):
    _S.events.append(("wait_flag", (src, dst, eid), _cur_scope(), _S.line))


def SET_CROSS_FLAG(pipe, flag, mode=2):
    _S.events.append(("set_cross_flag", (pipe, flag, mode), _cur_scope(), _S.line))


def WAIT_CROSS_FLAG(flag, pipe=""):
    _S.events.append(("wait_cross_flag", (flag, pipe), _cur_scope(), _S.line))


def BARRIER_ALL():
    _S.events.append(("barrier_all", None, _cur_scope(), _S.line))


def PIPE_BARRIER(pipe):
    _S.events.append(("pipe_barrier", pipe, _cur_scope(), _S.line))


def SYNC_ALL():
    _S.events.append(("sync_all", None, _cur_scope(), _S.line))
