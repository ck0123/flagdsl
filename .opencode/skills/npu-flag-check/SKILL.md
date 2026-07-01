---
name: npu-flag-check
description: >
  Validate flag/sync correctness in Ascend NPU tilelang kernel code.
  Use after writing or modifying any tilelang-ascend kernel that uses
  T.set_flag / T.wait_flag / T.set_cross_flag / T.wait_cross_flag /
  T.barrier_all / T.annotate_address. Catches the most common agent mistakes:
  (1) flag (src, dst, eventId) triple mismatches that deadlock the core,
  (2) cross-scope flag pairs broken between T.Scope("C") and T.Scope("V"),
  (3) address overlaps in T.annotate_address that cause data corruption,
  (4) loop eventId reuse without strict set→wait alternation.
  Runs in milliseconds, no NPU hardware required.
argument-hint: >
  Path to the kernel.py (and optionally kernel.flagdsl.py if already authored).
---

# npu-flag-check Skill

Static checker for Ascend NPU tilelang kernel flag/sync bugs.

This skill is invoked from inside the `npu-ast-flag-check` repo. The checker
itself is pure Python in `flagdsl/` — agents import it directly, no install
needed.

## When to Use

Invoke this skill after writing or editing any tilelang kernel that contains:
- `T.set_flag` / `T.wait_flag` (intra-core pipe synchronization)
- `T.set_cross_flag` / `T.wait_cross_flag` (Cube ↔ Vector cross-core sync)
- `T.annotate_address` (manual L1/L0C/UB buffer address assignment)
- Loops that reuse eventIds across iterations (ping-pong double buffering)

Skip if the kernel only uses `T.copy` / `T.gemm_v0` / elementwise ops without
explicit flag management.

## Workflow

### Step 1: Author the flagDSL version

Given `kernel.py`, produce `kernel.flagdsl.py` alongside it. Apply these
rewrites mechanically:

| Original statement | DSL output |
|---|---|
| `import tilelang`, `from tilelang import ...` | `from flagdsl.builtins import *` |
| `@tilelang.jit(...)` / `@T.prim_func` | delete |
| `def main(Q: T.Tensor(...), ...):` | `def main():` (drop typed args) |
| `B, S, H, D = 1, 128, 1, 512` | keep — provides concrete loop bounds |
| `with T.Kernel(*dims, is_npu=True) as (cid, vid):` | `cid, vid = 0, 0` |
| `with T.Scope("C"):` | `with SCOPE("C"):` |
| `for k in T.serial(...):` | `for k in SERIAL(...):` |
| `T.ceildiv(a, b)` | `CEILDIV(a, b)` |
| `T.if_then_else(c, t, f)` | `IF_THEN_ELSE(c, t, f)` |
| `T.set_flag(src, dst, eid)` | `SET_FLAG(src, dst, eid)` |
| `T.wait_flag(src, dst, eid)` | `WAIT_FLAG(src, dst, eid)` |
| `T.set_cross_flag(pipe, flag, mode=2)` | `SET_CROSS_FLAG(pipe, flag, mode=2)` — keep `mode=` explicit if original had it |
| `T.wait_cross_flag(flag)` | `WAIT_CROSS_FLAG(flag)` |
| `T.barrier_all()` / `T.pipe_barrier(p)` / `T.sync_all()` | `BARRIER_ALL()` / `PIPE_BARRIER(p)` / `SYNC_ALL()` |
| `T.copy(...)` / `T.gemm_v0(...)` / `T.tile.add(...)` / `T.reduce_*(...)` | `pass` |
| `T.alloc_ub/L1/L0C/L0A/L0B(...)` | delete (R8/R10 read original, not DSL) |
| `T.annotate_address({...})` | delete (R8 reads original) |
| `pid = i % 2` etc. scalar assignments | keep — needed for ping-pong analysis |
| `if ...:` / `else:` | keep |
| `if __name__ == "__main__":` block | delete |
| `torch.*` / `argparse.*` | delete |

The DSL must be valid Python that runs end-to-end without tilelang installed.

### Step 2: Invoke check

```python
from flagdsl import check

result = check("kernel.py", "kernel.flagdsl.py")

if result.is_clean():
    print("✓ no flag issues detected")
else:
    for v in result.violations:
        print(v)
```

### Step 3: Interpret violations

Each `Violation` has `rule_id`, `severity`, `line`, `message`, `suggestion`:

- **ERROR** (`R1`, `R2`, `R8`, `R12`): kernel will deadlock or corrupt data. Fix.
- **WARN** (`R3`, `R4`, `R5`, `R9`, `R10`, `R11`, `R13`): suspicious pattern. Review.
- **VERIFIER** (special): the DSL rewrite is structurally wrong — agent dropped,
  invented, or altered a flag call. Redo the rewrite.

### Step 4: Fix and re-check

Edit the kernel, re-author the DSL, re-check. The verifier guarantees that
structural mismatches between original and DSL are caught, so if the rewrite
is wrong you'll see VERIFIER violations before any rule fires.

## Rule Reference

See `RULES.md` in the repo root for full semantics and examples.

## Limitations

- Single-file only. If the kernel project spans multiple `.py` files, inline them.
- No triton-ascend gluon mbarrier support.
- R5 uses event-stream heuristics without explicit pid tracking. May produce
  WARN on legitimate ping-pong prefetch patterns — verify against orig.
- Address check (R8/R9/R10) requires `block_M`, `dim`, etc. to be literal
  integers in the kernel. Symbolic shapes are preserved as strings and skipped.
