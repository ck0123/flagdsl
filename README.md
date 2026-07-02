# flagdsl

**Static flag/sync checker for Ascend NPU kernel code, designed for agent use.**

flagdsl is a tool for AI coding agents (opencode / claude-code / codex / etc.)
to validate that the flag/sync logic in Ascend NPU kernels they author is
internally consistent. It is **not** an on-device runtime — it does not execute
the kernel on NPU hardware, does not require tilelang/torch/CANN installed, and
produces no runnable binary. It is purely a static analysis tool that catches
the most common agent mistakes (flag triple mismatches, cross-scope lockups,
address overlaps, etc.) **before** the agent's output is compiled or flashed.

## Scope

**Currently supports**: `tilelang-ascend` kernels (T.set_flag / T.wait_flag /
T.set_cross_flag / T.wait_cross_flag / T.barrier_all / T.annotate_address).

**Does not support** (planned for future versions):
- `triton-ascend` gluon mbarrier (different sync primitive — see Phase 3.1)
- On-device execution / numerical correctness verification
- Multi-file kernel projects

If you're an agent writing tilelang-ascend code with explicit flag management,
this tool is for you. If you want to actually run the kernel, use tilelang
directly.

## Status

**v0.1.0** — 176/176 UT pass, 28/28 real tilelang-ascend examples zero false positives (including 179-flag `xattention.py`).

## Quick Start

```python
from flagdsl import check

# After authoring kernel.flagdsl.py alongside kernel.py:
result = check("kernel.py", "kernel.flagdsl.py")

if result.is_clean():
    print("✓ no flag issues detected")
else:
    for v in result.violations:
        print(v)
```

For agent-loop integration, see `SKILL.md`. For rule reference, see `RULES.md`.

## What It Catches

| Rule | Severity | Catches |
|------|----------|---------|
| R1 | ERROR | `wait_flag` without matching `set_flag` (any of 5 ping-pong patterns) |
| R2 | ERROR | `cross_flag` count mismatch, same-scope lockup, missing set/wait |
| R3 | WARN | Invalid pipe name (typo detection: `mt2` → suggests `mte2`) |
| R4 | WARN | `eventId` out of hardware range [0, 31] |
| R8 | ERROR | `annotate_address` overlap (data corruption) |
| R9 | WARN | Mixed annotate (some buffers annotated, some not) |
| R10 | WARN | UB/L1/L0C capacity overflow |
| R11 | WARN | 3+ consecutive `barrier_all` on distinct source lines |
| R12 | ERROR | `wait_flag` referencing `eventId` never set anywhere |
| R13 | WARN | `T.Scope` re-entrant nesting |

R5/R6/R7 are reserved slots (superseded by iter_ctx-aware R1/R2).

## End-to-End Workflow

How an agent uses flagdsl inside a coding loop:

```
                ┌─────────────────────────────────────────────┐
                │  Code Agent (opencode / claude-code / ...)  │
                │                                             │
                │  1. Task: "write flash_attn for tilelang"   │
                │  2. Read SKILL.md → knows the rewrite rules │
                │  3. Write kernel.py (with T.set_flag etc.)  │
                │  4. Author kernel.flagdsl.py per SKILL.md:  │
                │     - T.set_flag  → SET_FLAG                │
                │     - T.copy/gemm → pass                    │
                │     - T.alloc_*  → delete                   │
                │     - pid = i % 2  → keep (scalar assign)   │
                │  5. Call:                                    │
                │     from flagdsl import check               │
                │     result = check("kernel.py",             │
                │                  "kernel.flagdsl.py")       │
                └──────────────────┬──────────────────────────┘
                                   │
                                   ▼
                  ┌────────────────────────────────┐
                  │  flagdsl.check()               │
                  │  (pure Python, no NPU env)     │
                  └────────────────┬───────────────┘
                                   │
            ┌──────────────────────┼──────────────────────┐
            ▼                      ▼                      ▼
   [Verifier]              [Runner]                [Rules × 13]
   AST 1:1 mapping:        exec + settrace:       R1/R2/R3/...
   orig vs DSL             events with            check events
   signature bag match     (kind, args,           + buffers
   + expression norm       scope, iter_ctx,       + address_map
   (pid+2 ≡ 2+pid)         line)
            │                      │                      │
            └──────────────────────┼──────────────────────┘
                                   ▼
                          ┌──────────────────┐
                          │  CheckResult     │
                          │  ├─ is_clean()   │
                          │  ├─ errors[]     │
                          │  ├─ warnings[]   │
                          │  └─ to_dict()    │
                          └──────────────────┘
                                   │
                ┌──────────────────┼──────────────────┐
                ▼                  ▼                  ▼
         is_clean=True      errors>0           verifier_failures
                │                  │                  │
                ▼                  ▼                  ▼
         agent 提交/测试    agent 修 kernel      agent 重写 DSL
                          (修三元组/地址/       (修结构错：漏改/
                           循环顺序)             多写/残留 T.xxx)
```

### Layered Checks (defense in depth)

| Layer | What | Catches | Time |
|-------|------|---------|------|
| **Verifier** | AST signature bag matching | DSL dropped/altered/invented flag ops; residual `T.xxx` | < 10ms |
| **Syntax** | `try: ast.parse()` | Python syntax errors in DSL | < 5ms |
| **Rules** | 13 rules across 4 layers | R1 set/wait pairing, R2 cross_flag scope, R8 address overlap, ... | < 50ms |
| **Allowlist** | YAML exception matching | Known-legal patterns (downgrade ERROR → INFO) | < 1ms |

Verifier is the first line of defense — if agent's DSL is structurally wrong,
rules never fire (no noise from misreads).

### Key Design Decision: iter_ctx

Every recorded event carries a 5-tuple: `(kind, args, scope, iter_ctx, line)`.
The `iter_ctx` is a snapshot of all loop variable values when the event fired.
This enables R1 to support **5 ping-pong pairing patterns** without false positives:

```
Pattern 1: Same-iter pairing          SET(eid=N, iter=K) → WAIT(eid=N, iter=K)
Pattern 2: Outer-set broadcast         SET(eid=N, iter=()) → WAIT(eid=N, iter=K)
Pattern 3: Cross-iter prefetch         SET(eid=N, iter=K) → WAIT(eid=N, iter=K+1)
Pattern 4: Inner-set / outer-wait      SET(eid=N, iter=K) → WAIT(eid=N, iter=())
Pattern 5: Cross-iter overwrite        new SET supersedes unconsumed earlier SET
```

This is what allows the tool to handle real kernels like `expert_chunk_gated_delta_rule.py`
(pid = i%2 double-buffer) and `xattention.py` (179 flag ops, symbolic eventIds)
without false positives.

## Internal Architecture

```
flagdsl/              ← agent imports this
├── api.py            ★ check() entry point + CheckResult
├── builtins.py       SCOPE/SET_FLAG/... + iter_stack tracking
├── runner.py         exec + sys.settrace
├── verifier.py       ast.unparse signature matching + expression norm
├── address_reader.py extract alloc/annotate from orig (for R8/R10)
├── allowlist.py      YAML exception mechanism
├── ir.py             Event/Violation/Severity dataclasses
└── rules/            13 rules across 4 layers
engine/checker.py     internal orchestration
```

## Tools

- **`scripts/dsl_skeleton.py`** — AST-based DSL draft generator. Handles 14/14 complex tilelang examples (22-179 flag ops) without manual fixup.
- **`scripts/eval_agent_rewrite.py`** — Holdout set evaluation. Runs skeleton + check on 5 reserved files.
- **`allowlist.yaml`** — YAML exception mechanism for known false positives.

## Limitations

- Single-file only (28 real examples are all single-file; multi-file would need cross-file import resolution).
- No triton-ascend gluon mbarrier support (different sync primitive — separate skill).
- Address check (R8/R9/R10) requires literal `block_M`, `dim` etc. Symbolic shapes skipped.

## Repository

```
flagdsl/
├── flagdsl/              # Public package (agent imports this)
│   ├── api.py            # check() entry point
│   ├── builtins.py       # SCOPE/SET_FLAG/... + iter_stack tracking
│   ├── runner.py         # exec + sys.settrace
│   ├── verifier.py       # ast.unparse signature matching
│   ├── address_reader.py # extract alloc/annotate from orig
│   ├── allowlist.py      # YAML exception mechanism
│   ├── ir.py             # Event/Violation/Severity dataclasses
│   └── rules/            # 13 rules across 4 layers
├── engine/checker.py     # Internal orchestration
├── scripts/
│   ├── dsl_skeleton.py   # AST-based DSL generator
│   └── eval_agent_rewrite.py
├── tests/                # 173 tests, 28 real fixtures, 5 holdout
├── SKILL.md              # Agent-facing skill doc
├── RULES.md              # Full rule reference
├── DESIGN.md             # Architecture deep-dive
└── docs/plans/           # Implementation plan + revision log
```

## License

MIT
