---
name: npu-flag-check
description: >
  Validate Ascend NPU tilelang flag/sync correctness with flagdsl v2. Use
  after writing or modifying tilelang-ascend kernels or .flagdsl.py fixtures
  that use T.set_flag, T.wait_flag, T.set_cross_flag, T.wait_cross_flag,
  T.barrier_all, T.pipe_barrier, or explicit T.Scope("C")/T.Scope("V").
  Checks core-based CubeCore/VectorCore flag semantics, cross_flag broadcast
  and collect counts, source issue order, scope/pipe legality, iter/state
  mistakes, and simulator deadlocks without requiring NPU hardware.
---

# npu-flag-check Skill

Use this skill inside the `flagdsl` repo when validating tilelang-ascend flag
logic. The current checker is `v2/`, not the old `flagdsl.check()` package.

## Current Model

- One AICore is modeled as one CubeCore plus two VectorCore instances.
- CubeCore actors are `CUBE.MTE2`, `CUBE.MTE1`, `CUBE.CUBE`, `CUBE.FixPipe`.
- VectorCore actors are `VEC0.*` and `VEC1.*` over `MTE2`, `VEC`, `MTE3`, `Scalar`.
- Intra flags are per core: `VEC0.MTE2->VEC` and `VEC1.MTE2->VEC` use independent flag spaces.
- `cross_flag mode=2` is modeled as C->V broadcast or V->C collect across the two VectorCores.
- Same-core flag/cross_flag issue order follows source order through `IssueOrderGate`; C/V cores still run concurrently.

## Workflow

### 1. Author or inspect a `.flagdsl.py` fixture

For an existing fixture, run it directly. For a new tilelang kernel, create a
minimal Python DSL skeleton that imports v2 builtins:

```python
from v2.runtime.builtins import *
```

Rewrite only synchronization-relevant operations:

| tilelang | flagdsl v2 |
|---|---|
| `with T.Scope("C"):` | `with SCOPE("C"):` |
| `with T.Scope("V"):` | `with SCOPE("V"):` |
| `for i in T.serial(n):` | `for i in SERIAL(n):` |
| `T.ceildiv(a, b)` | `CEILDIV(a, b)` |
| `T.if_then_else(c, t, f)` | `IF_THEN_ELSE(c, t, f)` |
| `T.set_flag(src, dst, eid)` | `SET_FLAG(src, dst, eid)` |
| `T.wait_flag(src, dst, eid)` | `WAIT_FLAG(src, dst, eid)` |
| `T.set_cross_flag(pipe, eid, mode=2)` | `SET_CROSS_FLAG(pipe, eid, mode=2)` |
| `T.wait_cross_flag(eid)` | `WAIT_CROSS_FLAG(eid)` |
| `T.barrier_all()` / `T.pipe_barrier(p)` / `T.sync_all()` | `BARRIER_ALL()` / `PIPE_BARRIER(p)` / `SYNC_ALL()` |
| data ops such as `T.copy`, `T.gemm`, elementwise, reduce | `pass` |

Keep scalar assignments and loop bounds used by event IDs, such as `pid = i % 2`.
Delete tensor allocations, decorators, torch setup, and `if __name__ == "__main__"` blocks.

### 2. Run v2

```python
from v2.runtime.runner import run_dsl

trace, sim, violations = run_dsl(
    "tests/fixtures/dsl/example.flagdsl.py",
    stall_limit=300,
    wait_timeout=0.5,
)

print("trace", len(trace), "done", all(a.done.is_set() for a in sim.actors))
for v in violations:
    print(v)
```

For all checked fixtures:

```bash
python3 -m pytest v2/tests/test_fixture_regression.py -q
```

For the full v2 suite:

```bash
python3 -m pytest v2/tests -q
```

Current baseline: `46 passed`, including 29 fixture regressions.

## Rule Surface

- `R2`: cross_flag count ratios under 1 CubeCore + 2 VectorCores.
- `R12`: intra flag set/wait count per `(src, dst, eid)`.
- `R14`: explicit C/V scope cannot use pipes owned only by the other core type.
- `R15`: `set_cross_flag(pipe, ...)` must be issued by a pipe owned by the current C/V scope. `SET_CROSS_FLAG("V", ...)` is valid in V scope.
- `R16`: flag state and iter relation checks for overwrite, empty wait, and residual pending state.
- `DEADLOCK`: simulator made no progress; inspect the violation message for the waiting actor and source line.

## Common Fixes

- If `R14` reports `set_flag("mte2", "v", ...)` in C scope, move it to V scope or replace the C/V synchronization with cross_flag.
- If `R15` reports `SET_CROSS_FLAG("FIX", ...)` in V scope, use a VectorCore issuing pipe such as `"V"` or `"MTE3"` when the original tilelang does so.
- If `R16` reports overwrite, preserve source issue order and ensure each reused event ID is consumed before the next set on the same core.
- If a fixture deadlocks but the original tilelang kernel looks valid, compare the DSL rewrite against the original kernel first. Past false positives came from rewrite errors and from missing same-core source issue ordering.

## References

- Current status: `docs/v2/CURRENT-STATE.md`
- v2 design notes: `v2/DESIGN.md`
- Architecture config: `v2/arch_config.json`
- Fixture regressions: `v2/tests/test_fixture_regression.py`
