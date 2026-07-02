"""Unit Actor: independent async agent that executes its instruction stream."""
import asyncio
from .ir import Instruction
from .flag_bus import FlagBus


# Pipe name (tilelang lowercase) -> arch unit name (uppercase)
_PIPE_TO_UNIT = {
    "mte2": "MTE2", "mte1": "MTE1", "m": "CUBE", "v": "VEC",
    "mte3": "MTE3", "fix": "FixPipe", "s": "Scalar",
}


def _to_unit(pipe: str) -> str:
    return _PIPE_TO_UNIT.get(pipe.lower(), pipe.upper())


class Unit:
    """A hardware unit (MTE2/MTE1/CUBE/FixPipe/VEC/MTE3) running async.

    Has its own instruction stream (static-filtered list) and pc.
    Each instruction is executed in order; flag ops go through FlagBus.
    """
    def __init__(self, name: str, core_id: int, instructions: list,
                 flag_bus: FlagBus, arch, unit_name: str = None,
                 core_type: str = None, core_idx: int = 0,
                 issue_gate=None):
        self.name = name
        self.unit_name = unit_name or name
        self.core_id = core_id
        self.core_type = core_type or ("VEC" if name.startswith("VEC") else "CUBE")
        self.core_idx = core_idx
        self.issue_key = (self.core_id, self.core_type, self.core_idx)
        self.issue_gate = issue_gate
        self.instructions = instructions
        self.flag_bus = flag_bus
        self.arch = arch
        self.pc = 0
        self.cur_instr = None  # instruction currently being executed (for diagnosis)
        self.done = asyncio.Event()
        self.done.set()  # set when finished; cleared when running

    async def run(self):
        self.done.clear()
        for self.pc, instr in enumerate(self.instructions):
            self.cur_instr = instr
            if self.issue_gate is not None:
                await self.issue_gate.wait_turn(self.issue_key, instr)
            await self._execute(instr)
            if self.issue_gate is not None:
                await self.issue_gate.finish_turn(self.issue_key, instr)
        self.cur_instr = None
        self.done.set()

    async def _execute(self, instr: Instruction):
        if instr.kind == "set_flag":
            src, dst, eid = instr.args
            await self.flag_bus.set_flag(
                self.core_id, self.core_type, self.core_idx,
                self.arch.resolve_pipe_unit(src), self.arch.resolve_pipe_unit(dst),
                eid, instr.iter_ctx, instr.line)
        elif instr.kind == "wait_flag":
            src, dst, eid = instr.args
            await self.flag_bus.wait_flag(
                self.core_id, self.core_type, self.core_idx,
                self.arch.resolve_pipe_unit(src), self.arch.resolve_pipe_unit(dst),
                eid, instr.iter_ctx, instr.line)
        elif instr.kind == "set_cross_flag":
            _pipe, eid, mode = instr.args
            await self.flag_bus.set_cross_flag(
                self.core_id, self.core_type, self.core_idx,
                eid, instr.iter_ctx, mode, instr.line)
        elif instr.kind == "wait_cross_flag":
            eid, _pipe = instr.args
            await self.flag_bus.wait_cross_flag(
                self.core_id, self.core_type, self.core_idx,
                eid, instr.iter_ctx, instr.line)
        elif instr.kind == "data_op":
            # T.copy/T.gemm: just a pc-advancing marker, no real data move
            pass
        elif instr.kind == "barrier_all":
            # Placeholder: in single-core mode this is a no-op
            pass
        elif instr.kind in ("enter_scope", "exit_scope"):
            pass
        else:
            pass
