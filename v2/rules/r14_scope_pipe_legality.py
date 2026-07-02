"""R14/R15: flag pipe legality under explicit C/V scope.

These rules catch cases where a source-level flag op mixes CubeCore-only and
VectorCore-only pipes inside the same explicit scope. Legacy K scope is left to
runner inference so existing inferred fixtures keep their old behavior.
"""
from ..model.ir import Violation


def _unit_for_pipe(arch, pipe: str) -> str:
    return arch.resolve_pipe_unit(str(pipe))


def _pipe_name(pipe: str) -> str:
    return str(pipe).lower()


def _scope_units(arch, scope: str) -> set:
    if scope == "C":
        return set(arch.cube_core_units)
    if scope == "V":
        return set(arch.vec_core_units)
    return set()


def _bad_units_for_scope(arch, scope: str, units: set) -> set:
    allowed = _scope_units(arch, scope)
    if not allowed:
        return set()
    return {unit for unit in units if unit not in allowed}


class R14_IntraFlagScopeLegality:
    """Check set_flag/wait_flag pipes belong to the explicit C/V scope."""
    id = "R14"

    def check(self, trace=None, sim=None, arch=None, instructions=None,
              flat_instructions=None):
        if arch is None or instructions is None:
            return []

        vs = []
        for instr in instructions:
            if instr.kind not in ("set_flag", "wait_flag"):
                continue
            if instr.scope not in ("C", "V"):
                continue
            src, dst, eid = instr.args
            src_unit = _unit_for_pipe(arch, src)
            dst_unit = _unit_for_pipe(arch, dst)
            bad = _bad_units_for_scope(arch, instr.scope, {src_unit, dst_unit})
            if not bad:
                continue

            allowed = sorted(_scope_units(arch, instr.scope))
            vs.append(Violation(
                rule_id=self.id,
                severity="ERROR",
                line=instr.line,
                message=(
                    f"{instr.kind}({src}->{dst}, eid={eid}) is in "
                    f"{instr.scope} scope but uses pipe unit(s) "
                    f"{sorted(bad)}; allowed units are {allowed}"
                ),
                suggestion=(
                    "move this intra flag to the matching C/V scope, or use "
                    "cross_flag for CubeCore↔VectorCore synchronization"
                ),
            ))
        return vs


class R15_CrossFlagPipeLegality:
    """Check set_cross_flag issuing pipe belongs to the explicit C/V scope."""
    id = "R15"

    def check(self, trace=None, sim=None, arch=None, instructions=None,
              flat_instructions=None):
        if arch is None or instructions is None:
            return []

        vs = []
        for instr in instructions:
            if instr.kind != "set_cross_flag":
                continue
            if instr.scope not in ("C", "V"):
                continue
            pipe, eid, mode = instr.args
            unit = _unit_for_pipe(arch, pipe)
            bad = _bad_units_for_scope(arch, instr.scope, {unit})
            if not bad:
                continue

            allowed = sorted(_scope_units(arch, instr.scope))
            vs.append(Violation(
                rule_id=self.id,
                severity="ERROR",
                line=instr.line,
                message=(
                    f"set_cross_flag(pipe={_pipe_name(pipe)}, eid={eid}, "
                    f"mode={mode}) is in {instr.scope} scope but pipe maps "
                    f"to {unit}; allowed issuing units are {allowed}"
                ),
                suggestion=(
                    "use a pipe owned by the current scope, e.g. FIX/MTE1/M "
                    "from C scope or V/MTE3/MTE2/S from V scope"
                ),
            ))
        return vs
