"""Execute a .flagdsl.py file and collect events.

Uses sys.settrace to capture line numbers so the agent doesn't have to
emit line markers manually.
"""
import sys
from pathlib import Path

from flagdsl.builtins import _S, _reset


def _make_globals(path: str) -> dict:
    return {
        "__name__": "__main__",
        "__file__": path,
        "__builtins__": __builtins__,
    }


def run_dsl(path: str):
    """Execute DSL file at `path`. Returns (events, buffers, address_map)."""
    _reset()
    src = Path(path).read_text()

    def tracer(frame, event, arg):
        if event == "line" and frame.f_code.co_filename == path:
            _S.line = frame.f_lineno
            return tracer
        if event == "call":
            return tracer
        return None

    sys.settrace(tracer)
    try:
        exec(compile(src, path, "exec"), _make_globals(path))
    finally:
        sys.settrace(None)
    return list(_S.events), dict(_S.buffers), dict(_S.address_map)
