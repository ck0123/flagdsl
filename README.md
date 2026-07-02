# flagdsl

Static flag/sync checker for Ascend NPU tilelang kernel code, designed for
agent use.

flagdsl v2 validates explicit flag logic without running on NPU hardware. It
executes a stripped `.flagdsl.py` representation of a tilelang-ascend kernel in
a Python asyncio simulator and reports flag pairing, cross-core sync,
scope/pipe, iter/state, and deadlock issues.

## Current Status

**v2 active baseline, 2026-07-02**

- Core-based AICore model: 1 CubeCore + 2 VectorCore per AICore.
- Intra flags are isolated per CubeCore/VectorCore flag space.
- `cross_flag mode=2` supports C->V broadcast and V->C collect.
- Same-core source issue order is preserved by `IssueOrderGate`.
- Active rules: `R2`, `R12`, `R14`, `R15`, `R16`, plus simulator `DEADLOCK`.
- Test baseline: `python3 -m pytest v2/tests -q` -> `46 passed`.
- Fixture baseline: 29 `.flagdsl.py` fixtures pass with zero violations.

The old v0 package API (`flagdsl.check(...)`) is no longer the current entry
point for this refactor. Use `v2.runtime.runner.run_dsl`.

## Quick Start

Run one fixture:

```python
from v2.runtime.runner import run_dsl

trace, sim, violations = run_dsl(
    "tests/fixtures/dsl/simple_fusion-matmul_add.flagdsl.py",
    stall_limit=300,
    wait_timeout=0.5,
)

print("trace", len(trace))
print("done", all(a.done.is_set() for a in sim.actors))
for v in violations:
    print(v)
```

Run the v2 suite:

```bash
python3 -m pytest v2/tests -q
```

Run only the 29 fixture regressions:

```bash
python3 -m pytest v2/tests/test_fixture_regression.py -q
```

## DSL Shape

Fixture files are normal Python and import v2 builtins:

```python
from v2.runtime.builtins import *

with SCOPE("C"):
    SET_CROSS_FLAG("FIX", 0)

with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
```

Important rewrites from tilelang:

| tilelang | flagdsl v2 |
|---|---|
| `with T.Scope("C"):` | `with SCOPE("C"):` |
| `with T.Scope("V"):` | `with SCOPE("V"):` |
| `for i in T.serial(n):` | `for i in SERIAL(n):` |
| `T.set_flag(src, dst, eid)` | `SET_FLAG(src, dst, eid)` |
| `T.wait_flag(src, dst, eid)` | `WAIT_FLAG(src, dst, eid)` |
| `T.set_cross_flag(pipe, eid, mode=2)` | `SET_CROSS_FLAG(pipe, eid, mode=2)` |
| `T.wait_cross_flag(eid)` | `WAIT_CROSS_FLAG(eid)` |
| data operations | `pass` |

Keep scalar expressions that feed event IDs and loop bounds. Delete tensor
allocations, decorators, torch setup, and launch code.

## Architecture

```
v2/
├── arch_config.json
├── model/
│   ├── arch_config.py
│   ├── flag_bus.py
│   ├── ir.py
│   └── unit.py
├── runtime/
│   ├── builtins.py
│   ├── runner.py
│   └── simulator.py
├── rules/
│   ├── r2_cross_flag_pair.py
│   ├── r12_intra_flag_pair.py
│   ├── r14_scope_pipe_legality.py
│   ├── r16_flag_state_iter.py
│   └── runner.py
└── tests/
    ├── test_core_based_runner.py
    ├── test_fixture_regression.py
    ├── test_r16_flag_state_iter.py
    ├── test_scope_pipe_legality.py
    └── test_smoke.py
```

## Rule Summary

| Rule | Severity | Catches |
|---|---|---|
| R2 | ERROR | `cross_flag` set/wait count mismatch under C->V broadcast or V->C collect |
| R12 | ERROR | intra `set_flag` / `wait_flag` count mismatch per `(src, dst, eid)` |
| R14 | ERROR | explicit C/V scope using pipe units owned by the other core type |
| R15 | ERROR | `set_cross_flag(pipe, ...)` issued from a pipe not owned by the current scope |
| R16 | ERROR | flag state overwrite, empty wait, iter relation mismatch, or tail pending state |
| DEADLOCK | ERROR | simulator no-progress deadlock with actor/source-line diagnosis |

## References

- **End-to-end workflow + ST watchdog**: `docs/v2/WORKFLOW.md` — agent + opencode + glm-5.2 + v2 data flow, two-layer ST, fixture layout, empirical results
- Current handoff state: `docs/v2/CURRENT-STATE.md`
- v2 design notes: `v2/DESIGN.md`
- Hardware dataflow notes: `docs/refs/ascend-dataflow.md`
- Agent-facing skill: `.opencode/skills/flagdsl/SKILL.md`

## Limitations

- `cross_flag mode=0/1` is not implemented.
- Current default simulation is one AICore.
- The fixture rewrite tool from v0 has not been rebuilt for v2.
- The checker models flag synchronization, not numerical correctness or
  hardware cycle timing.
