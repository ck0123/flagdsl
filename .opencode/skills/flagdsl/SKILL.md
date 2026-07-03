---
name: npu-flag-check
description: >
  Validate Ascend NPU tilelang flag/sync correctness with flagdsl v2. Use
  after writing or modifying tilelang-ascend kernels or .flagdsl.py programs
  that use T.set_flag, T.wait_flag, T.set_cross_flag, T.wait_cross_flag,
  T.barrier_all, T.pipe_barrier, or explicit T.Scope("C")/T.Scope("V").
  Applies to CubeCore/VectorCore flag semantics, cross_flag broadcast/collect,
  source issue order, scope/pipe legality, flag state mistakes, simulator
  deadlocks, and Ascend A2/A3/A5 dataflow reasoning.
---

# npu-flag-check Skill

Use this skill when validating tilelang-ascend flag logic with a flagdsl v2
runtime available in the current environment.

Goal: generate a focused `.flagdsl.py`, run the simulator/rules, analyze the
violations against Ascend dataflow semantics, and report actionable source-level
fixes without requiring NPU hardware.

## Current Model

- One AICore is modeled as one CubeCore plus two VectorCore instances.
- CubeCore actors are `CUBE.MTE2`, `CUBE.MTE1`, `CUBE.CUBE`, `CUBE.FixPipe`.
- VectorCore actors are `VEC0.*` and `VEC1.*` over `MTE2`, `VEC`, `MTE3`, `Scalar`.
- Intra flags are per core: `VEC0.MTE2->VEC` and `VEC1.MTE2->VEC` use independent flag spaces.
- `cross_flag mode=2` is modeled as C->V broadcast or V->C collect across the two VectorCores.
- Same-core flag/cross_flag issue order follows source order through `IssueOrderGate`; C/V cores still run concurrently.
- `iter_ctx` is diagnostic metadata only. R16 must judge flag state evolution, not numeric loop-iteration ordering.

## Workflow

### 1. Author or inspect a `.flagdsl.py` file

For an existing `.flagdsl.py` file, run it directly. For a new tilelang kernel, create a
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

### 2. Preserve synchronization shape

- Keep C/V scope boundaries exactly as in the kernel.
- Keep source order among `set_flag`, `wait_flag`, `set_cross_flag`, `wait_cross_flag`, barriers, and pipe barriers.
- Keep loops even when data ops are deleted; loop multiplicity is part of the flag state machine.
- Keep conditionals that guard sync operations or affect event IDs.
- Do not pair set/wait by loop variable names. A later sibling loop may legally consume a flag set in an earlier loop.

### 3. Run flagdsl v2

```python
from v2.runtime.runner import run_dsl

trace, sim, violations = run_dsl(
    "path/to/kernel.flagdsl.py",
    stall_limit=300,
    wait_timeout=0.5,
)

print("trace", len(trace), "done", all(a.done.is_set() for a in sim.actors))
for v in violations:
    print(v)
```

If `v2.runtime.runner` is not importable, locate or install the flagdsl v2
runtime first. Do not assume repository-local paths or fixed regression
baselines exist in the user's environment.

### 4. Analyze and report

Report in this order:

1. Whether the DSL rewrite appears faithful to the source kernel's sync shape.
2. The exact rule violation, source line, `(scope/core, src, dst, eid)` or cross_flag direction.
3. Whether the issue is a real kernel flag problem, a DSL rewrite problem, or a checker limitation.
4. The smallest suggested source-level fix. Prefer comments next to suspicious source lines when asked to annotate code.
5. Remaining limitations: data correctness, buffer identity, unsupported `cross_flag mode=0/1`, or hardware timing are outside current proof scope.

## Rule Surface

- `R2`: cross_flag count ratios under 1 CubeCore + 2 VectorCores.
- `R12`: intra flag set/wait count per `(src, dst, eid)`.
- `R14`: explicit C/V scope cannot use pipes owned only by the other core type.
- `R15`: `set_cross_flag(pipe, ...)` must be issued by a pipe owned by the current C/V scope. `SET_CROSS_FLAG("V", ...)` is valid in V scope.
- `R16`: flag state checks for overwrite, empty wait, and residual pending state.
- `DEADLOCK`: simulator made no progress; inspect the violation message for the waiting actor and source line.

## Common Fixes

- If `R14` reports `set_flag("mte2", "v", ...)` in C scope, move it to V scope or replace the C/V synchronization with cross_flag.
- If `R15` reports `SET_CROSS_FLAG("FIX", ...)` in V scope, use a VectorCore issuing pipe such as `"V"` or `"MTE3"` when the original tilelang does so.
- If `R16` reports overwrite, preserve source issue order and ensure each reused event ID is consumed before the next set on the same core.
- If `R16` reports empty wait, find the producer for the same `(scope/core, src, dst, eid)` and confirm it executes before the wait on the same state machine path.
- If a `.flagdsl.py` file deadlocks but the original tilelang kernel looks valid, compare the DSL rewrite against the original kernel first. Past false positives came from rewrite errors and from missing same-core source issue ordering.

## Ascend Dataflow Reference

Use this section as the embedded hardware semantic reference when generating or
reviewing flagdsl.

### A2 / A3 dataflow table

```text
from \ to │  GM    │  L1   │ L0A/B  │  BT   │  L0C  │  UB
──────────┼────────┼───────┼────────┼───────┼───────┼───────
 GM       │   -    │ MTE2  │   -    │   -   │   -   │ MTE2
 L1       │  MTE3  │   -   │ MTE1   │ MTE1  │   -   │   -
 L0A/B    │   -    │   -   │   -    │   -   │ CUBE  │   -
 BT       │   -    │   -   │   -    │   -   │ CUBE  │   -
 L0C      │FixPipe │FixPipe│   -    │   -   │   -   │   -
 UB       │ MTE3   │   -   │   -    │   -   │   -   │   -
```

Key constraints:

- L1 and UB have no direct path. Cube-side storage and VEC-side storage must exchange through GM.
- L0C has no FixPipe direct path to UB. Cube results for VEC must go L0C -> FixPipe -> GM -> MTE2 -> UB.
- L1 -> GM uses MTE3, sharing the store-out unit with UB -> GM.

### A5 dataflow table

```text
from \ to │  GM    │  L1   │ L0A/B  │  BT   │  L0C  │  UB
──────────┼────────┼───────┼────────┼───────┼───────┼───────
 GM       │   -    │ MTE2  │   -    │   -   │   -   │ MTE2
 L1       │  MTE3  │   -   │ MTE1   │ MTE1  │   -   │ MTE1
 L0A/B    │   -    │   -   │   -    │   -   │ CUBE  │   -
 BT       │   -    │   -   │   -    │   -   │ CUBE  │   -
 L0C      │FixPipe │FixPipe│   -    │   -   │   -   │FixPipe
 UB       │ MTE3   │ MTE3  │   -    │   -   │   -   │   -
```

A5 changes relative to A2/A3:

- L1 -> UB direct path is added through MTE1.
- L0C -> UB direct path is added through FixPipe. This path can carry NZ->ND, quant/dequant, and ReLU transforms, and is the preferred C->V direct path on A5.
- UB -> L1 direct path is added through MTE3.

### Storage units

| Unit | Role | A2/A3 capacity | A5 capacity | Notes |
|---|---|---|---|---|
| GM | Global memory | 32-64GB | 96GB | Device memory shared by all cores |
| L1 | Cube-side cache | 1MB | 512KB | Loaded from GM or stored back to GM |
| L0A/L0B | Cube input buffer | 64KB | 64KB | Matrix inputs for CUBE |
| BT (BiasTable) | Bias cache | - | - | TPosition C2; physically shared with or near L0C; stores small bias tiles |
| L0C | Cube output buffer | 128KB | 256KB | CUBE accumulation output |
| UB | Vector-side buffer | 192-256KB | 248KB | VEC working memory |

### Pipe semantics

- `MTE1`: L1 -> L0A/L0B/BT on A2/A3/A5; L1 -> UB only on A5.
- `MTE2`: GM -> L1 / GM -> UB.
- `MTE3`: UB -> GM / L1 -> GM on A2/A3/A5; UB -> L1 only on A5.
- `FixPipe`: L0C -> L1 / GM on A2/A3/A5; L0C -> UB only on A5, optionally with NZ->ND, quant/dequant, or ReLU.
- `CUBE`: L0A + L0B (+ BT) -> L0C matrix compute and bias accumulation.
- `VEC`: elementwise/reduce work on UB.
- `Scalar`: scalar address/control unit and flag issuer/consumer. It can set/wait flags with MTE2, MTE3, and VEC, and is often used for V self-sync or V<->MTE transfer staging.

### Unit lists by arch

A2/A3:

- C scope: MTE2 load, MTE1 load, CUBE compute, FixPipe store.
- V scope: VEC compute, Scalar compute/control, MTE3 store.

A5:

- C scope: MTE2, MTE1, CUBE, FixPipe.
- V scope: VEC0, VEC1, Scalar, MTE3.

### Intra-core flag topology

Use the checker's architecture configuration as the implementation source of
truth when it is available. Summary:

A2/A3:

- MTE2 <-> MTE1, MTE2 <-> VEC, MTE2 <-> Scalar.
- MTE1 -> CUBE.
- CUBE -> FixPipe.
- FixPipe <-> VEC, FixPipe <-> Scalar.
- VEC <-> MTE3, VEC <-> Scalar.
- Scalar <-> MTE2, Scalar <-> VEC, Scalar <-> MTE3.
- MTE3 <-> MTE2, MTE3 <-> Scalar.

A5:

- MTE2 <-> MTE1, MTE2 <-> VEC0, MTE2 <-> VEC1, MTE2 <-> Scalar.
- MTE1 -> CUBE.
- CUBE -> FixPipe.
- FixPipe <-> VEC0, FixPipe <-> VEC1, FixPipe <-> Scalar.
- VEC0 <-> MTE3, VEC0 <-> Scalar.
- VEC1 <-> MTE3, VEC1 <-> Scalar.
- Scalar <-> MTE2, Scalar <-> VEC0, Scalar <-> VEC1, Scalar <-> MTE3.
- MTE3 <-> MTE2, MTE3 <-> Scalar.

### R2 cross_flag scope pairing and path constraints

- C scope pipe units: MTE1 for L1 -> L0A/B/BT and on A5 L1 -> UB; MTE2 for GM -> L1; CUBE; FixPipe for L0C -> L1/GM and on A5 L0C -> UB.
- V scope pipe units: MTE2 for GM -> UB; MTE3 for UB -> GM and on A5 UB -> L1; VEC; Scalar.
- C->V direct path:
  - A2/A3: no direct path. Use GM: L0C -> FixPipe -> GM -> MTE2 -> UB.
  - A5: FixPipe L0C -> UB is the only legal direct path.
- V->C direct path:
  - A2/A3: no direct path. Use GM: UB -> MTE3 -> GM -> MTE2 -> L1.
  - A5: MTE3 UB -> L1 is the direct path.

### R6 cross-scope timing dependencies

- A5 C->V sync point: after C-scope FixPipe L0C -> UB completes, V scope may read UB. Model as `set_cross_flag("fix", eid, mode=2)` and `wait_cross_flag(eid)`.
- A2/A3 C->V sync point: after C-scope FixPipe -> GM completes and before V-scope MTE2 GM -> UB starts. A `barrier_all` may also be required for GM visibility.
- V->C sync point: after V-scope MTE3 UB -> GM completes and before C-scope MTE2 GM -> L1 starts.

### cross_flag mode semantics

- `mode=0`: among all AIC/AIV.
- `mode=1`: among same-group AIVs.
- `mode=2`: among same-group AIC and AIV; this is the modeled/default mode.

Current limitation: flagdsl does not fully model mode 0/1. If one kernel uses
the same `eid` with different modes, the checker may conflate them or reject
unsupported modes depending on the path.

### Main data paths for manual checks

A2/A3:

1. Pure Cube: GM -> MTE2 -> L1 -> MTE1 -> L0A/B -> CUBE -> L0C -> FixPipe -> GM.
2. Cube to Vec: GM -> MTE2 -> L1 -> MTE1 -> L0A/B -> CUBE -> L0C -> FixPipe -> GM -> MTE2 -> UB -> MTE3 -> GM.
3. Cube with bias: GM -> MTE2 -> L1 -> MTE1 -> BT -> CUBE -> L0C -> FixPipe -> GM.
4. Pure Vec: GM -> MTE2 -> UB -> MTE3 -> GM.

A5:

1. Pure Cube: GM -> MTE2 -> L1 -> MTE1 -> L0A/B -> CUBE -> L0C -> FixPipe -> GM.
2. Cube to Vec direct: GM -> MTE2 -> L1 -> MTE1 -> L0A/B -> CUBE -> L0C -> FixPipe -> UB -> MTE3 -> GM.
3. Cube with bias: GM -> MTE2 -> L1 -> MTE1 -> BT -> CUBE -> L0C -> FixPipe -> GM/UB.
4. Pure Vec: GM -> MTE2 -> UB -> MTE3 -> GM.
5. L1 <-> UB direct on A5: L1 -> MTE1 -> UB; UB -> MTE3 -> L1.
