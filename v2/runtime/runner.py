"""v2 runner: exec .flagdsl.py with v2 builtins, dispatch instructions per unit.

Pipeline:
  1. exec DSL file (which uses `from v2.runtime.builtins import *`)
     → _S.instructions (flat list with iter_ctx)
  2. Filter instructions per unit by arch paths
  3. Run Simulator with these per-unit streams
  4. Return trace
"""
import asyncio
import sys
from pathlib import Path
from typing import Optional

from . import builtins as _B
from ..model.arch_config import load_arch, ArchConfig, ActorSpec
from ..runtime.simulator import Simulator


FLAG_KINDS = frozenset({
    "set_flag",
    "wait_flag",
    "set_cross_flag",
    "wait_cross_flag",
})

DSL_FLAG_TOKENS = (
    "SET_FLAG(",
    "WAIT_FLAG(",
    "SET_CROSS_FLAG(",
    "WAIT_CROSS_FLAG(",
)


def dsl_mentions_flag_calls(path: str) -> bool:
    """Return True when the DSL text contains explicit flag calls."""
    src = Path(path).read_text()
    return any(token in src for token in DSL_FLAG_TOKENS)


def flag_instructions_from_sim(sim: Simulator) -> list:
    """Return dispatched flag instructions from all actor streams."""
    flags = []
    for actor in sim.actors:
        flags.extend(i for i in actor.instructions if i.kind in FLAG_KINDS)
    return flags


def _execution_guard_violations(path: str, flat_instrs: list, trace: list) -> list:
    if not dsl_mentions_flag_calls(path):
        return []

    flag_instrs = [instr for instr in flat_instrs if instr.kind in FLAG_KINDS]
    if not flag_instrs:
        from ..model.ir import Violation
        return [Violation(
            rule_id="DSL_EXECUTION", severity="ERROR", line=0,
            message=(
                "DSL source contains flag calls but execution dispatched 0 "
                "flag instructions; this is an empty-execution fake pass"
            ),
            suggestion=(
                "check auto-invoke arguments and swallowed exceptions in the "
                "DSL fixture"
            ),
        )]

    if not trace:
        from ..model.ir import Violation
        return [Violation(
            rule_id="DSL_EXECUTION", severity="ERROR", line=0,
            message=(
                f"DSL dispatched {len(flag_instrs)} flag instructions but "
                "produced 0 runtime trace events"
            ),
            suggestion="check whether all actors were filtered out or blocked before issuing flags",
        )]

    return []


def _make_globals(path: str) -> dict:
    """Build globals for exec: v2 builtins + standard builtins."""
    g = {
        "__name__": "__main__",
        "__file__": path,
        "__builtins__": __builtins__,
    }
    for name in dir(_B):
        if not name.startswith("_"):
            g[name] = getattr(_B, name)
    return g


def _exec_dsl(path: str) -> list:
    """Exec DSL file, return captured Instructions."""
    _B._reset()
    src = Path(path).read_text()

    def tracer(frame, event, arg):
        if event == "line" and frame.f_code.co_filename == path:
            _B._set_line(frame.f_lineno)
            return tracer
        if event == "call":
            return tracer
        return None

    sys.settrace(tracer)
    try:
        exec(compile(src, path, "exec"), _make_globals(path))
    finally:
        sys.settrace(None)
    return list(_B._S.instructions)


# Pipe name (used in set_flag/wait_flag src/dst) -> arch unit name
# tilelang uses lowercase pipe names; arch_config uses uppercase unit names.
PIPE_TO_UNIT = {
    "mte2": "MTE2",
    "mte1": "MTE1",
    "m":    "CUBE",      # "m" = matrix pipe = Cube unit
    "v":    "VEC",       # A5 has VEC0/VEC1 but tilelang still says "v"
    "mte3": "MTE3",
    "fix":  "FixPipe",
    "s":    "Scalar",    # not in arch_config yet; flagged for future
}


def _pipe_to_unit(pipe: str, arch: Optional[ArchConfig] = None) -> str:
    """Map a tilelang pipe name to the canonical unit name for a core."""
    if arch is not None:
        return arch.resolve_pipe_unit(pipe)
    return PIPE_TO_UNIT.get(pipe.lower(), pipe.upper())


def _vec_units(arch: ArchConfig) -> list:
    """All VEC unit names in arch (e.g. ['VEC0', 'VEC1'] for A2/A3/A5)."""
    return [s.actor_name for s in arch.actor_specs() if s.core_type == "VEC" and s.unit_name == "VEC"]


def _flag_scope(src_unit: str, dst_unit: str, instr_scope: str,
                arch: ArchConfig) -> str:
    if instr_scope != "K":
        return instr_scope
    vec_only = set(arch.vec_core_units) - set(arch.cube_core_units)
    cube_only = set(arch.cube_core_units) - set(arch.vec_core_units)
    units = {src_unit, dst_unit}
    if units & vec_only:
        return "V"
    if units & cube_only:
        return "C"
    return "K"


def _filter_for_actor(spec: ActorSpec, instructions: list, arch: ArchConfig) -> list:
    """Pick instructions belonging to this concrete core-local actor.

    set_flag(src, dst, eid): src/dst are pipe names.
      - C scope maps to the CubeCore-local pipe actors.
      - V scope is replicated to each VectorCore-local pipe actor.

    set_cross_flag / wait_cross_flag: scope-based dispatch with multi-VEC.
      - C scope set → CUBE (single set, hardware broadcasts to all VECs)
      - C scope wait → CUBE (single wait, hardware collects from all VECs)
      - V scope set → ALL VECs (each VEC issues its own set)
      - V scope wait → ALL VECs (each VEC issues its own wait)
    """
    mine = []
    for instr in instructions:
        k = instr.kind
        if k == "set_flag":
            src, dst, _ = instr.args
            src_unit = _pipe_to_unit(src, arch)
            dst_unit = _pipe_to_unit(dst, arch)
            scope = _flag_scope(src_unit, dst_unit, instr.scope, arch)
            if (scope == spec.scope and src_unit == spec.unit_name
                    and (instr.scope != "K" or spec.core_idx == 0)):
                mine.append(instr)
        elif k == "wait_flag":
            src, dst, _ = instr.args
            src_unit = _pipe_to_unit(src, arch)
            dst_unit = _pipe_to_unit(dst, arch)
            scope = _flag_scope(src_unit, dst_unit, instr.scope, arch)
            if (scope == spec.scope and dst_unit == spec.unit_name
                    and (instr.scope != "K" or spec.core_idx == 0)):
                mine.append(instr)
        elif k == "set_cross_flag":
            if instr.scope == "C" and spec.core_type == "CUBE" and spec.unit_name == "CUBE":
                mine.append(instr)
            elif instr.scope == "V" and spec.core_type == "VEC" and spec.unit_name == "VEC":
                mine.append(instr)
        elif k == "wait_cross_flag":
            if instr.scope == "C" and spec.core_type == "CUBE" and spec.unit_name == "CUBE":
                mine.append(instr)
            elif instr.scope == "V" and spec.core_type == "VEC" and spec.unit_name == "VEC":
                mine.append(instr)
        elif k in ("barrier_all", "sync_all", "pipe_barrier", "enter_scope", "exit_scope"):
            mine.append(instr)
    return mine


def _filter_for_unit(unit_name: str, instructions: list, arch: ArchConfig) -> list:
    """Backward-compatible wrapper for older tests/helpers."""
    for spec in arch.actor_specs():
        if spec.actor_name == unit_name or spec.unit_name == unit_name:
            return _filter_for_actor(spec, instructions, arch)
    raise KeyError(f"unit '{unit_name}' not in arch {arch.key}")


def run_dsl(path: str, arch_key: Optional[str] = None,
            num_cores: Optional[int] = None,
            stall_limit: int = 500, wait_timeout: float = 1.0):
    """Exec DSL file, run simulator, return (trace, simulator, violations).

    Violations come from rules (R2 etc.) running over the trace. Rules run
    even if the simulator deadlocks (using the partial trace collected
    before the deadlock).
    """
    arch = load_arch(arch_key)
    if num_cores is None:
        num_cores = 1

    instructions = _exec_dsl(path)

    unit_instrs = {}
    for core_id in range(num_cores):
        for spec in arch.actor_specs():
            unit_instrs[(core_id, spec.actor_name)] = _filter_for_actor(
                spec, instructions, arch)

    sim = Simulator(arch, num_cores=num_cores,
                    stall_limit=stall_limit, wait_timeout=wait_timeout)

    deadlock_err = None
    try:
        trace = asyncio.run(sim.simulate(unit_instrs))
    except Exception as e:
        from .simulator import DeadlockError
        if isinstance(e, DeadlockError):
            deadlock_err = e
            trace = list(sim.trace)  # partial trace collected before deadlock
        else:
            raise

    # Run rules over the (possibly partial) trace + static instructions
    from ..rules.runner import run_rules
    # Pass BOTH original (pre-filter) and flat (post-filter, per-unit) instructions:
    # - R12 (intra flag count) uses original — filter splits set/wait across actors
    # - R2 (cross flag count) uses flat — multi-VEC broadcast is reflected in flat
    flat_instrs = []
    for instr_list in unit_instrs.values():
        flat_instrs.extend(instr_list)
    violations = run_rules(trace, sim=sim, arch=arch,
                           instructions=instructions,
                           flat_instructions=flat_instrs)
    violations.extend(_execution_guard_violations(path, flat_instrs, trace))
    if deadlock_err:
        from ..model.ir import Violation
        violations.append(Violation(
            rule_id="DEADLOCK", severity="ERROR", line=0,
            message=str(deadlock_err),
            suggestion="check the per-actor diagnosis above for which wait is stuck "
                       "and whether the set unit's stream has a matching set",
        ))
    return trace, sim, violations
