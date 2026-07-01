# npu-ast-flag-check

Static checker for Ascend NPU tilelang kernel flag/sync bugs.

## Status

**v0.1.0** — 173/173 UT pass, 28/28 real tilelang-ascend examples zero false positives (including 179-flag `xattention.py`).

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

## Architecture

```
agent writes kernel.py
       │
       ▼
[1] Skeleton generator (scripts/dsl_skeleton.py) → kernel.flagdsl.py
       │   OR agent manually authors DSL per SKILL.md
       ▼
[2] Verifier (flagdsl/verifier.py)
       │   ast.unparse signature matching with expression normalization
       │   (handles commutative ops: pid+2 ≡ 2+pid)
       ▼
[3] Runner (flagdsl/runner.py)
       │   exec + sys.settrace → events with (kind, args, scope, iter_ctx, line)
       ▼
[4] Rules (flagdsl/rules/*.py) — 13 rules across 4 layers
       │
       ▼
[5] CheckResult → agent interprets
```

Key design: **iter_ctx** tracks loop iteration in every event. This enables:
- Ping-pong pattern analysis (`pid = i % 2`)
- Cross-iter prefetch (`set` in iter N, `wait` in iter N+1)
- Outer-set broadcast (`set` once outside loop, `wait` each iter)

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
npu-ast-flag-check/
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
