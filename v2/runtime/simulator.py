"""Simulator: orchestrates async unit actors, collects trace, detects deadlock."""
import asyncio

from ..model.arch_config import ArchConfig
from ..model.flag_bus import FlagBus, UnsupportedModeError
from ..model.unit import Unit
from ..model.ir import TraceEvent


_ORDERED_KINDS = {
    "set_flag", "wait_flag", "set_cross_flag", "wait_cross_flag",
}


class IssueOrderGate:
    """Preserve source issue order inside one CubeCore/VectorCore.

    Pipe actors model execution resources, but tilelang still emits flag
    statements in TIR order. Without this gate, a producer pipe actor can run
    past a source-level wait and overwrite the same event id.
    """
    def __init__(self, order_map: dict):
        self.order_map = {
            key: sorted(orders)
            for key, orders in order_map.items()
            if orders
        }
        self.pos = {key: 0 for key in self.order_map}
        self.cond = asyncio.Condition()

    def _is_ordered(self, key, instr) -> bool:
        return (
            instr.kind in _ORDERED_KINDS
            and getattr(instr, "issue_order", -1) >= 0
            and key in self.order_map
        )

    async def wait_turn(self, key, instr):
        if not self._is_ordered(key, instr):
            return
        order = instr.issue_order
        async with self.cond:
            await self.cond.wait_for(
                lambda: self.order_map[key][self.pos[key]] == order)

    async def finish_turn(self, key, instr):
        if not self._is_ordered(key, instr):
            return
        async with self.cond:
            self.pos[key] += 1
            self.cond.notify_all()


class SimulationError(Exception):
    pass


class DeadlockError(SimulationError):
    def __init__(self, message, waiting_actors=None):
        super().__init__(message)
        self.waiting_actors = waiting_actors or []


class Simulator:
    def __init__(self, arch: ArchConfig, num_cores: int = 1,
                 stall_limit: int = 500, wait_timeout: float = 1.0):
        self.arch = arch
        self.num_cores = num_cores
        self.stall_limit = stall_limit
        self.wait_timeout = wait_timeout
        self.flag_bus = FlagBus(
            vector_core_count=arch.vector_cores_per_aicore)
        self.trace: list = []
        self.logical_clock = 0
        self.actors: list = []

        self.flag_bus.set_trace_callback(self._record_event)

    def _record_event(self, core_id, unit, iter_ctx, kind, args, line):
        self.trace.append(TraceEvent(
            core_id=core_id, unit=unit, iter_ctx=iter_ctx,
            kind=kind, args=args, line=line, clock=self.logical_clock
        ))
        self.logical_clock += 1

    async def _deadlock_watchdog(self):
        """If logical_clock stalls for stall_limit yields, raise DeadlockError
        with per-actor diagnosis (which line, which instr, waiting for what)."""
        last_clock = 0
        stall = 0
        while not self._all_done():
            await asyncio.sleep(0)
            if self.logical_clock == last_clock:
                stall += 1
                if stall >= self.stall_limit:
                    diag = self._diagnose_deadlock()
                    raise DeadlockError(
                        f"no progress in {self.stall_limit} yields;\n{diag}",
                        waiting_actors=[u.name for u in self.actors if not u.done.is_set()],
                    )
            else:
                stall = 0
                last_clock = self.logical_clock

    def _all_done(self) -> bool:
        return all(u.done.is_set() for u in self.actors)

    def _diagnose_deadlock(self) -> str:
        """Build a per-actor diagnosis string showing where each is stuck."""
        lines = []
        for u in self.actors:
            if u.done.is_set():
                continue
            instr = u.cur_instr
            if instr is None:
                lines.append(f"  {u.name} (core={u.core_id}): finished loop but not marked done?")
                continue
            if instr.kind == "wait_flag":
                src, dst, eid = instr.args
                set_unit = self.arch.resolve_pipe_unit(src)
                wait_unit = self.arch.resolve_pipe_unit(dst)
                key = (u.core_id, u.core_type, u.core_idx, set_unit, wait_unit, eid)
                ev = self.flag_bus.intra.get(key)
                set_state = "PENDING" if (ev and ev.is_set()) else "no set seen"
                set_unit_actor = next((
                    a for a in self.actors
                    if a.core_id == u.core_id
                    and a.core_type == u.core_type
                    and a.core_idx == u.core_idx
                    and a.unit_name == set_unit
                ), None)
                has_set_in_stream = False
                if set_unit_actor:
                    has_set_in_stream = any(
                        i.kind == "set_flag" and i.args == (src, dst, eid)
                        for i in set_unit_actor.instructions
                    )
                lines.append(
                    f"  {u.name} (core={u.core_id}) stuck at L{instr.line} "
                    f"wait_flag(src={src}, dst={dst}, eid={eid}, iter={instr.iter_ctx}); "
                    f"flag state: {set_state}; "
                    f"{set_unit_actor.name if set_unit_actor else src}'s stream "
                    f"has matching set: {has_set_in_stream}"
                )
            elif instr.kind == "wait_cross_flag":
                eid = instr.args[0]
                if u.core_type == "VEC":
                    set_unit_actors = [
                        a for a in self.actors
                        if a.core_id == u.core_id
                        and a.core_type == "CUBE"
                        and a.unit_name == "CUBE"
                    ]
                else:
                    set_unit_actors = [
                        a for a in self.actors
                        if a.core_id == u.core_id
                        and a.core_type == "VEC"
                        and a.unit_name == "VEC"
                    ]
                has_set_in_stream = any(
                    any(
                        i.kind == "set_cross_flag" and i.args[1] == eid
                        for i in a.instructions
                    )
                    for a in set_unit_actors
                )
                lines.append(
                    f"  {u.name} (core={u.core_id}) stuck at L{instr.line} "
                    f"wait_cross_flag(eid={eid}, iter={instr.iter_ctx}); "
                    f"complementary set unit(s): {[a.name for a in set_unit_actors] or 'none'}; "
                    f"stream has matching set: {has_set_in_stream}"
                )
            else:
                lines.append(
                    f"  {u.name} (core={u.core_id}) at L{instr.line} "
                    f"{instr.kind} {instr.args} iter={instr.iter_ctx}"
                )
        return "\n".join(lines)

    async def simulate(self, unit_instructions: dict):
        """unit_instructions: {(core_id, unit_name) -> list[Instruction]}"""
        self.actors = []
        for core_id in range(self.num_cores):
            for spec in self.arch.actor_specs():
                instrs = unit_instructions.get((core_id, spec.actor_name))
                if instrs is None:
                    legacy = unit_instructions.get((core_id, spec.unit_name), [])
                    instrs = [
                        i for i in legacy
                        if getattr(i, "scope", spec.scope) in ("", "K", spec.scope)
                    ]
                actor = Unit(
                    name=spec.actor_name, core_id=core_id,
                    instructions=instrs, flag_bus=self.flag_bus,
                    arch=self.arch, unit_name=spec.unit_name,
                    core_type=spec.core_type, core_idx=spec.core_idx,
                )
                self.actors.append(actor)
        order_map = {}
        for actor in self.actors:
            key = actor.issue_key
            for instr in actor.instructions:
                if (instr.kind in _ORDERED_KINDS
                        and getattr(instr, "issue_order", -1) >= 0):
                    order_map.setdefault(key, set()).add(instr.issue_order)
        issue_gate = IssueOrderGate(order_map)
        for actor in self.actors:
            actor.issue_gate = issue_gate

        # Single flat gather: all actors + watchdog. When watchdog raises
        # DeadlockError, gather cancels all actor tasks cleanly.
        tasks = [u.run() for u in self.actors] + [self._deadlock_watchdog()]
        try:
            await asyncio.gather(*tasks)
        except UnsupportedModeError as e:
            raise SimulationError(str(e)) from e
        return self.trace
