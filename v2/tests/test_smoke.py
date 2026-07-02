"""Smoke test: single core, one CUBE set + one VEC wait, should pair cleanly."""
import asyncio
import sys
from pathlib import Path

# Add v2 parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from v2.model.arch_config import load_arch
from v2.model.ir import Instruction
from v2.runtime.simulator import Simulator


def test_basic_cross_flag_pair():
    """CUBE sets cross_flag(0) at iter=(0,), VEC waits cross_flag(0) at iter=(0,).
    Should complete without deadlock."""
    arch = load_arch("a2a3")
    sim = Simulator(arch, num_cores=1, stall_limit=500, wait_timeout=1.0)

    cube_instrs = [
        Instruction(kind="set_cross_flag", args=("fix", 0, 2),
                    iter_ctx=(0,), line=10, scope="C"),
    ]
    vec_instrs = [
        Instruction(kind="wait_cross_flag", args=(0, "fix"),
                    iter_ctx=(0,), line=20, scope="V"),
    ]
    unit_instr = {(0, "CUBE"): cube_instrs, (0, "VEC"): vec_instrs}

    trace = asyncio.run(sim.simulate(unit_instr))

    # Both actors should have completed
    assert all(a.done.is_set() for a in sim.actors), \
        f"deadlock: actors not done: {[a.name for a in sim.actors if not a.done.is_set()]}"

    # Trace should contain set + wait
    kinds = [e.kind for e in trace]
    assert "set_cross_flag" in kinds, f"no set_cross_flag in trace: {kinds}"
    assert "wait_cross_flag" in kinds, f"no wait_cross_flag in trace: {kinds}"

    # Set should come before wait (lower clock)
    set_ev = next(e for e in trace if e.kind == "set_cross_flag")
    wait_ev = next(e for e in trace if e.kind == "wait_cross_flag")
    assert set_ev.clock < wait_ev.clock, \
        f"set clock {set_ev.clock} should < wait clock {wait_ev.clock}"

    print(f"OK: basic_cross_flag_pair, {len(trace)} events, "
          f"set@clock{set_ev.clock} wait@clock{wait_ev.clock}")


def test_missing_set_deadlock():
    """VEC waits but CUBE never sets → deadlock, watchdog raises."""
    arch = load_arch("a2a3")
    sim = Simulator(arch, num_cores=1, stall_limit=100, wait_timeout=0.5)

    cube_instrs = []  # CUBE does nothing
    vec_instrs = [
        Instruction(kind="wait_cross_flag", args=(0, "fix"),
                    iter_ctx=(0,), line=20, scope="V"),
    ]
    unit_instr = {(0, "CUBE"): cube_instrs, (0, "VEC"): vec_instrs}

    from v2.runtime.simulator import DeadlockError
    try:
        asyncio.run(sim.simulate(unit_instr))
        assert False, "should have raised DeadlockError"
    except DeadlockError as e:
        assert "VEC" in str(e) or "no progress" in str(e), \
            f"unexpected deadlock message: {e}"
        print(f"OK: missing_set_deadlock detected: {e}")


def test_intra_flag_pair():
    """MTE2 sets flag → MTE1 waits. Intra-core pair, not cross_flag."""
    arch = load_arch("a2a3")
    sim = Simulator(arch, num_cores=1)

    mte2_instrs = [
        Instruction(kind="set_flag", args=("mte2", "mte1", 0),
                    iter_ctx=(0,), line=5, scope="C"),
    ]
    mte1_instrs = [
        Instruction(kind="wait_flag", args=("mte2", "mte1", 0),
                    iter_ctx=(0,), line=10, scope="C"),
    ]
    unit_instr = {(0, "MTE2"): mte2_instrs, (0, "MTE1"): mte1_instrs}

    trace = asyncio.run(sim.simulate(unit_instr))
    assert all(a.done.is_set() for a in sim.actors)
    kinds = [e.kind for e in trace]
    assert "set_flag" in kinds and "wait_flag" in kinds
    print(f"OK: intra_flag_pair, {len(trace)} events")


if __name__ == "__main__":
    test_basic_cross_flag_pair()
    test_missing_set_deadlock()
    test_intra_flag_pair()
    print("\nAll smoke tests passed.")
