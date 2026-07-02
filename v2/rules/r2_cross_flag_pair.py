"""R2: cross_flag set/wait count must match per (eid, core_id).

mode=2 cross_flag with 1 CubeCore + N VectorCores per AICore:
  - C→V (set in C scope, wait in V scope): 1 set corresponds to N waits
    (CubeCore sets once, each VectorCore waits once)
  - V→C (set in V scope, wait in C scope): N sets correspond to 1 wait
    (each VectorCore sets once, CubeCore waits once after collecting all)

R2 checks count ratios against arch.vector_cores_per_aicore.
"""
from dataclasses import dataclass, field
from ..model.ir import Violation


@dataclass
class _Counts:
    set_n: int = 0
    wait_n: int = 0
    set_lines: list = field(default_factory=list)
    set_scopes: list = field(default_factory=list)
    wait_lines: list = field(default_factory=list)
    wait_scopes: list = field(default_factory=list)


class R2_CrossFlagPairCount:
    """Check cross_flag set/wait count per (eid, core_id) with multi-VEC semantics."""
    id = "R2"

    def check(self, trace=None, sim=None, arch=None, instructions=None,
              flat_instructions=None):
        # R2 uses FLAT (post-filter) instructions — multi-VEC broadcast is
        # reflected there (V scope set/wait_cross_flag is replicated per VEC).
        instrs = flat_instructions if flat_instructions is not None else instructions
        if instrs is None and sim is not None:
            instrs = []
            for actor in sim.actors:
                instrs.extend(actor.instructions)
        if instrs is None or arch is None:
            return []

        n_vector_cores = arch.vector_cores_per_aicore

        per_key: dict = {}
        for instr in instrs:
            if instr.kind == "set_cross_flag":
                _, eid, _ = instr.args
                core = 0
                key = (eid, core)
                c = per_key.setdefault(key, _Counts())
                c.set_n += 1
                c.set_lines.append(instr.line)
                c.set_scopes.append(instr.scope)
            elif instr.kind == "wait_cross_flag":
                eid = instr.args[0]
                core = 0
                key = (eid, core)
                c = per_key.setdefault(key, _Counts())
                c.wait_n += 1
                c.wait_lines.append(instr.line)
                c.wait_scopes.append(instr.scope)

        vs = []
        for (eid, core), c in per_key.items():
            # Determine direction from scopes
            set_in_c = "C" in c.set_scopes
            set_in_v = "V" in c.set_scopes
            wait_in_c = "C" in c.wait_scopes
            wait_in_v = "V" in c.wait_scopes

            # C→V: set in C, wait in V. Expected: set_n * N == wait_n
            # V→C: set in V, wait in C. Expected: set_n == wait_n * N
            if set_in_c and wait_in_v and not set_in_v and not wait_in_c:
                # C→V
                expected_waits = c.set_n * n_vector_cores
                if c.wait_n != expected_waits:
                    vs.append(Violation(
                        rule_id="R2", severity="ERROR", line=c.wait_lines[0],
                        message=f"cross_flag(eid={eid}, core={core}) C→V: "
                                f"{c.set_n} set (C) but {c.wait_n} wait (V), "
                                f"expected {expected_waits} "
                                f"(={c.set_n}×{n_vector_cores} VectorCores)",
                        suggestion=f"C→V broadcast: 1 set must be paired with {n_vector_cores} waits "
                                   f"(one per VectorCore). Add {expected_waits - c.wait_n} more wait, "
                                   f"or remove extra set."))
            elif set_in_v and wait_in_c and not set_in_c and not wait_in_v:
                # V→C
                expected_sets = c.wait_n * n_vector_cores
                if c.set_n != expected_sets:
                    vs.append(Violation(
                        rule_id="R2", severity="ERROR", line=c.set_lines[0],
                        message=f"cross_flag(eid={eid}, core={core}) V→C: "
                                f"{c.set_n} set (V) but {c.wait_n} wait (C), "
                                f"expected {expected_sets} sets "
                                f"(={c.wait_n}×{n_vector_cores} VectorCores)",
                        suggestion=f"V→C collect: {n_vector_cores} sets (one per VectorCore) must be paired "
                                   f"with 1 wait. Add {expected_sets - c.set_n} more set, "
                                   f"or remove extra wait."))
            else:
                # Mixed or same-scope: fall back to strict 1:1
                if c.set_n != c.wait_n:
                    vs.append(Violation(
                        rule_id="R2", severity="ERROR", line=c.set_lines[0] if c.set_lines else c.wait_lines[0],
                        message=f"cross_flag(eid={eid}, core={core}): "
                                f"{c.set_n} set vs {c.wait_n} wait (scopes set={set(c.set_scopes)}, wait={set(c.wait_scopes)}); "
                                f"expected 1:1 for same-scope/mixed",
                        suggestion="check scope placement of set/wait"))
        return vs
