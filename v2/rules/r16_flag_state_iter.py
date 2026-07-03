"""R16: flag state must evolve as set -> wait without overwrite.

The simulator intentionally does not include iter_ctx in FlagBus keys because
hardware flags are state machines that can span loop iterations. R16 checks the
resulting trace state:
- set while the same flag is still pending is an overwrite
- wait while no compatible set is pending is an empty wait
- paired set/wait iter_ctx must flow forward in nested loop execution order
- pending flags at the end are reported only when the simulation completed
"""
from dataclasses import dataclass, field

from ..model.ir import Violation


@dataclass
class _Pending:
    iter_ctx: tuple
    line: int
    unit: str


@dataclass
class _C2VPending:
    iter_ctx: tuple
    line: int
    unit: str
    remaining_vec_idxs: set = field(default_factory=set)


def _core_identity(unit: str) -> tuple[str, int]:
    if unit.startswith("VEC"):
        head = unit.split(".", 1)[0]
        idx = int(head[3:] or "0")
        return "VEC", idx
    return "CUBE", 0


def _is_prefix(a: tuple, b: tuple) -> bool:
    return len(a) <= len(b) and b[:len(a)] == a


def _is_lexically_forward(a: tuple, b: tuple) -> bool:
    """True when b is reached after a in nested loop iteration order."""
    for left, right in zip(a, b):
        if left == right:
            continue
        return left < right
    return False


def _iter_relation_ok(set_ctx: tuple, wait_ctx: tuple) -> bool:
    if set_ctx == wait_ctx:
        return True
    if _is_prefix(set_ctx, wait_ctx) or _is_prefix(wait_ctx, set_ctx):
        return True
    return _is_lexically_forward(set_ctx, wait_ctx)


def _iter_message(set_ctx: tuple, wait_ctx: tuple) -> str:
    return (f"iter_ctx mismatch: set at iter={set_ctx}, "
            f"wait at iter={wait_ctx}")


class R16_FlagStateIter:
    """Check per-flag state evolution and conservative iter_ctx pairing."""
    id = "R16"

    def check(self, trace=None, sim=None, arch=None, instructions=None,
              flat_instructions=None):
        if not trace:
            return []

        vector_core_count = 1
        if arch is not None:
            vector_core_count = arch.vector_cores_per_aicore

        intra_pending: dict = {}
        c2v_pending: dict = {}
        v2c_pending: dict = {}
        vs = []

        for ev in sorted(trace, key=lambda e: e.clock):
            core_type, core_idx = _core_identity(ev.unit)
            if ev.kind == "set_flag":
                src, dst, eid = ev.args
                key = (ev.core_id, core_type, core_idx, src, dst, eid)
                prev = intra_pending.get(key)
                if prev is not None:
                    vs.append(Violation(
                        rule_id=self.id, severity="ERROR", line=ev.line,
                        message=(
                            f"intra flag({src}->{dst}, eid={eid}) overwritten "
                            f"on {ev.unit}: previous set L{prev.line} "
                            f"iter={prev.iter_ctx}, new set L{ev.line} "
                            f"iter={ev.iter_ctx} before wait"),
                        suggestion="use a different eid for ping-pong or move the wait before the next set"))
                intra_pending[key] = _Pending(ev.iter_ctx, ev.line, ev.unit)

            elif ev.kind == "wait_flag":
                src, dst, eid = ev.args
                key = (ev.core_id, core_type, core_idx, src, dst, eid)
                pending = intra_pending.get(key)
                if pending is None:
                    vs.append(Violation(
                        rule_id=self.id, severity="ERROR", line=ev.line,
                        message=(
                            f"intra flag({src}->{dst}, eid={eid}) wait on "
                            f"{ev.unit} has no pending set at iter={ev.iter_ctx}"),
                        suggestion="add the matching set before this wait or fix the eid/iter schedule"))
                    continue
                if not _iter_relation_ok(pending.iter_ctx, ev.iter_ctx):
                    vs.append(Violation(
                        rule_id=self.id, severity="ERROR", line=ev.line,
                        message=(
                            f"intra flag({src}->{dst}, eid={eid}) "
                            f"{_iter_message(pending.iter_ctx, ev.iter_ctx)} "
                            f"(set L{pending.line}, wait L{ev.line})"),
                        suggestion="align set/wait iter_ctx or use a ping-pong eid for cross-iter flow"))
                intra_pending.pop(key, None)

            elif ev.kind == "set_cross_flag":
                _pipe, eid, _mode = ev.args
                if core_type == "CUBE":
                    key = (ev.core_id, eid)
                    prev = c2v_pending.get(key)
                    if prev is not None and prev.remaining_vec_idxs:
                        vs.append(Violation(
                            rule_id=self.id, severity="ERROR", line=ev.line,
                            message=(
                                f"cross_flag(eid={eid}) C->V overwritten: "
                                f"previous C set L{prev.line} iter={prev.iter_ctx} "
                                f"still has waits pending for VEC{sorted(prev.remaining_vec_idxs)}, "
                                f"new set L{ev.line} iter={ev.iter_ctx}"),
                            suggestion="wait on every VectorCore before reusing the same cross_flag eid"))
                    c2v_pending[key] = _C2VPending(
                        iter_ctx=ev.iter_ctx,
                        line=ev.line,
                        unit=ev.unit,
                        remaining_vec_idxs=set(range(vector_core_count)),
                    )
                else:
                    key = (ev.core_id, eid)
                    per_vec = v2c_pending.setdefault(key, {})
                    prev = per_vec.get(core_idx)
                    if prev is not None:
                        vs.append(Violation(
                            rule_id=self.id, severity="ERROR", line=ev.line,
                            message=(
                                f"cross_flag(eid={eid}) VEC{core_idx}->C overwritten: "
                                f"previous set L{prev.line} iter={prev.iter_ctx}, "
                                f"new set L{ev.line} iter={ev.iter_ctx} before C wait"),
                            suggestion="ensure CubeCore waits before this VectorCore reuses the eid"))
                    per_vec[core_idx] = _Pending(ev.iter_ctx, ev.line, ev.unit)

            elif ev.kind == "wait_cross_flag":
                _set_info, eid, _mode = ev.args
                key = (ev.core_id, eid)
                if core_type == "VEC":
                    pending = c2v_pending.get(key)
                    if pending is None:
                        vs.append(Violation(
                            rule_id=self.id, severity="ERROR", line=ev.line,
                            message=(
                                f"cross_flag(eid={eid}) VEC{core_idx} wait has "
                                f"no pending C set at iter={ev.iter_ctx}"),
                            suggestion="add the CubeCore set before this VectorCore wait"))
                        continue
                    if core_idx not in pending.remaining_vec_idxs:
                        vs.append(Violation(
                            rule_id=self.id, severity="ERROR", line=ev.line,
                            message=(
                                f"cross_flag(eid={eid}) VEC{core_idx} waits twice "
                                f"for C set L{pending.line} before a new C set"),
                            suggestion="remove the duplicate wait or add a new C set"))
                        continue
                    if not _iter_relation_ok(pending.iter_ctx, ev.iter_ctx):
                        vs.append(Violation(
                            rule_id=self.id, severity="ERROR", line=ev.line,
                            message=(
                                f"cross_flag(eid={eid}) C->V "
                                f"{_iter_message(pending.iter_ctx, ev.iter_ctx)} "
                                f"(set L{pending.line}, wait L{ev.line})"),
                            suggestion="align cross_flag set/wait loop placement"))
                    pending.remaining_vec_idxs.remove(core_idx)
                    if not pending.remaining_vec_idxs:
                        c2v_pending.pop(key, None)
                else:
                    per_vec = v2c_pending.get(key, {})
                    missing = [
                        idx for idx in range(vector_core_count)
                        if idx not in per_vec
                    ]
                    if missing:
                        vs.append(Violation(
                            rule_id=self.id, severity="ERROR", line=ev.line,
                            message=(
                                f"cross_flag(eid={eid}) C wait missing set(s) "
                                f"from VEC{missing} at iter={ev.iter_ctx}"),
                            suggestion="ensure every VectorCore sets before CubeCore waits"))
                        continue
                    for idx, pending in sorted(per_vec.items()):
                        if not _iter_relation_ok(pending.iter_ctx, ev.iter_ctx):
                            vs.append(Violation(
                                rule_id=self.id, severity="ERROR", line=ev.line,
                                message=(
                                    f"cross_flag(eid={eid}) VEC{idx}->C "
                                    f"{_iter_message(pending.iter_ctx, ev.iter_ctx)} "
                                    f"(set L{pending.line}, wait L{ev.line})"),
                                suggestion="align cross_flag set/wait loop placement"))
                    v2c_pending.pop(key, None)

        if sim is not None and all(a.done.is_set() for a in sim.actors):
            vs.extend(self._tail_violations(
                intra_pending, c2v_pending, v2c_pending))
        return vs

    def _tail_violations(self, intra_pending, c2v_pending, v2c_pending):
        vs = []
        for (_core, _kind, _idx, src, dst, eid), pending in intra_pending.items():
            vs.append(Violation(
                rule_id=self.id, severity="ERROR", line=pending.line,
                message=(
                    f"intra flag({src}->{dst}, eid={eid}) set at L{pending.line} "
                    f"iter={pending.iter_ctx} is never waited"),
                suggestion="add a matching wait or remove the residual set"))
        for (_core, eid), pending in c2v_pending.items():
            if pending.remaining_vec_idxs:
                vs.append(Violation(
                    rule_id=self.id, severity="ERROR", line=pending.line,
                    message=(
                        f"cross_flag(eid={eid}) C set at L{pending.line} "
                        f"iter={pending.iter_ctx} is not waited by "
                        f"VEC{sorted(pending.remaining_vec_idxs)}"),
                    suggestion="add missing VectorCore waits or remove the residual set"))
        for (_core, eid), per_vec in v2c_pending.items():
            for idx, pending in sorted(per_vec.items()):
                vs.append(Violation(
                    rule_id=self.id, severity="ERROR", line=pending.line,
                    message=(
                        f"cross_flag(eid={eid}) VEC{idx} set at L{pending.line} "
                        f"iter={pending.iter_ctx} is never collected by CubeCore"),
                    suggestion="add the CubeCore wait or remove the residual set"))
        return vs
