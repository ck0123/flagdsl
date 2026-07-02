"""R12: intra flag set/wait count must match per (src, dst, eid).

intra flag (set_flag/wait_flag) is per-Core 1:1 — each set must have exactly
one wait, and vice versa. Checks the static instruction stream (not trace)
because deadlocks may prevent later waits from executing.

Note: This rule checks total count per (src, dst, eid) across all scopes.
Under multi-VectorCore, each VectorCore executes its own set+wait, so the
total count is N_vec × (per-Core count). The 1:1 ratio still holds at the
total level (e.g. 2 VectorCore each set+wait once = 2 set : 2 wait).

Cases this rule catches:
- wait without any set (e.g. opt_gdn_solve_tril: MTE2 wait(fix→mte2, 0) but
  FixPipe never sets) → set_n=0, wait_n>0
- set without any wait → set_n>0, wait_n=0
- count mismatch (e.g. 3 set vs 2 wait) → likely missing one wait
"""
from dataclasses import dataclass, field
from ..model.ir import Violation


@dataclass
class _Counts:
    set_n: int = 0
    wait_n: int = 0
    set_lines: list = field(default_factory=list)
    wait_lines: list = field(default_factory=list)


class R12_IntraFlagPairCount:
    """Check intra flag set/wait count per (src, dst, eid)."""
    id = "R12"

    def check(self, trace=None, sim=None, arch=None, instructions=None,
              flat_instructions=None):
        # R12 uses ORIGINAL (pre-filter) instructions — filter dispatches
        # set/wait to different actors (MTE2 gets set, VEC gets wait), which
        # would split the count. Source-level count is what we want.
        if instructions is None and sim is not None:
            instructions = []
            for actor in sim.actors:
                instructions.extend(actor.instructions)
        if instructions is None:
            return []

        per_key: dict = {}
        for instr in instructions:
            if instr.kind == "set_flag":
                src, dst, eid = instr.args
                key = (src, dst, eid)
                c = per_key.setdefault(key, _Counts())
                c.set_n += 1
                c.set_lines.append(instr.line)
            elif instr.kind == "wait_flag":
                src, dst, eid = instr.args
                key = (src, dst, eid)
                c = per_key.setdefault(key, _Counts())
                c.wait_n += 1
                c.wait_lines.append(instr.line)

        vs = []
        for (src, dst, eid), c in per_key.items():
            if c.set_n == c.wait_n:
                continue
            if c.set_n < c.wait_n:
                # More waits than sets — waits will deadlock
                vs.append(Violation(
                    rule_id="R12", severity="ERROR", line=c.wait_lines[0],
                    message=f"intra flag({src}→{dst}, eid={eid}): "
                            f"{c.wait_n} wait_flag but only {c.set_n} set_flag "
                            f"(wait at L{c.wait_lines}, set at L{c.set_lines})",
                    suggestion=f"add {c.wait_n - c.set_n} more set_flag('{src}','{dst}',{eid}), "
                               f"or remove the extra wait"))
            else:
                # More sets than waits — residual PENDING
                vs.append(Violation(
                    rule_id="R12", severity="ERROR", line=c.set_lines[0],
                    message=f"intra flag({src}→{dst}, eid={eid}): "
                            f"{c.set_n} set_flag but only {c.wait_n} wait_flag "
                            f"(set at L{c.set_lines}, wait at L{c.wait_lines})",
                    suggestion=f"add {c.set_n - c.wait_n} more wait_flag('{src}','{dst}',{eid}), "
                               f"or remove the extra set"))
        return vs
