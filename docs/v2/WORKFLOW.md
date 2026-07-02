# End-to-End Workflow

How a tilelang kernel flows from raw `.py` → flagdsl v2 violations, and how
that flow is watched by ST.

## Big Picture

```
┌──────────────────────────────────────────────────────────────────────┐
│                    Agent Workflow (per kernel)                       │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   raw tilelang kernel (.py)       ┌─ .opencode/skills/flagdsl/      │
│        │                          │   SKILL.md                       │
│        │  read                    │   (translation table +           │
│        ▼                          │    run_dsl invocation)           │
│   opencode agent ◀────────────────┘                                 │
│   (default model: glm-5.2 via z.ai)                                 │
│        │                                                            │
│        │  translate per SKILL.md:                                   │
│        │    - keep sync ops (set/wait flag, cross_flag, barrier)    │
│        │    - data ops (copy/gemm/elementwise) → pass               │
│        │    - strip tensors, decorators, torch setup                │
│        ▼                                                            │
│   .flagdsl.py (uses v2.runtime.builtins)                            │
│        │                                                            │
│        │  from v2.runtime.runner import run_dsl                     │
│        │  trace, sim, violations = run_dsl(<.flagdsl.py>)           │
│        ▼                                                            │
│   violations?                                                       │
│      ├─ 0     → kernel flag logic checks out                       │
│      └─ > 0   → R2 / R12 / R14 / R15 / R16 / DEADLOCK              │
│                 with src line + per-actor diagnosis                 │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

The agent never touches NPU hardware — v2 is a pure-Python asyncio
simulator that models 1 CubeCore + 2 VectorCore per AICore.

## Manual Run (one kernel)

```bash
# 1. From the repo root, drop the tilelang kernel into holdout/
cp /path/to/TileLang-Ascend/examples/<dir>/<kernel>.py tests/fixtures/holdout/

# 2. Run opencode (default model is glm-5.2 via z.ai)
opencode run --auto --dir "$(pwd)" "Read .opencode/skills/flagdsl/SKILL.md, \
translate tests/fixtures/holdout/<kernel>.py to /tmp/<kernel>.flagdsl.py, \
then run v2.runtime.runner.run_dsl on it and print violations."

# 3. Inspect the agent's stdout — TRACE_LEN / ALL_DONE / VIOLATION_COUNT
#    plus one VIOLATION line per violation.

# 4. If 0 violations and ALL_DONE=True, the translation is a new ground
#    truth — promote to fixtures/dsl/:
cp /tmp/<kernel>.flagdsl.py tests/fixtures/dsl/<dir>-<kernel>.flagdsl.py
python3 -m pytest v2/tests/test_fixture_regression.py -q
```

## ST Watchdog: Two Layers

```
Fast layer (every PR, no LLM, ~0.3s)
├── v2/tests/test_fixture_regression.py
│     parametrize over tests/fixtures/dsl/*.flagdsl.py
│     assert 0 violations + all actors done
│
└── v2/tests/test_negative_regression.py
      parametrize over tests/fixtures/dsl_negative/*.flagdsl.py
      assert > 0 violations + expected rule_ids present
      (EXPECTED_RULES table maps fixture name → required rule set)

Slow layer (opt-in, calls real LLM, ~170s per case)
└── v2/tests/test_agent_e2e_st.py
      parametrize over tests/fixtures/holdout_negative/*.py
      spawn `opencode run --auto` per case, parse v2 stdout, assert
      invariant: buggy kernel → flagdsl catches it after agent translation
      Gate: RUN_LLM_ST=1 env var + opencode CLI installed
```

## Fixture Layout (data contracts)

```
tests/fixtures/
├── dsl/             v2 ground truth — known-good translations
│                    (fast positive: must produce 0 violations)
│                    32 fixtures, covering flash_attn / linear_attention /
│                    sparse_attn / moe / conv1d / xattention / …
│
├── holdout/         raw tilelang .py kernels — ST input data
│                    (slow positive input; not run by default)
│                    8 kernels, including 3 glm-5.2-translated ones in dsl/
│
├── dsl_negative/    v2 negative ground truth — known-buggy translations
│                    (fast negative: must produce violations + expected rules)
│                    1 fixture: elementwise_add_eventid_bug → {R12, DEADLOCK}
│
└── holdout_negative/ raw buggy tilelang .py kernels — ST input data
                     (slow negative input; seeded into by test_agent_e2e_st)
                     1 kernel: elementwise_add_eventid_bug.py
```

The four directories form two axes:
- **dsl*  ↔  holdout***: v2 translation (runnable) ↔ raw tilelang (input)
- **\*  vs  \*_negative**: known-good ↔ known-buggy

Adding a new ST case is one of:
- New positive: drop raw tilelang into `holdout/`, translate once via the
  manual run above, promote translation to `dsl/`. Fast layer picks it up.
- New negative: drop buggy tilelang into `holdout_negative/`, seed
  `EXPECTED_RULES` in both `test_negative_regression.py` and
  `test_agent_e2e_st.py`, translate once, promote to `dsl_negative/`.

## Empirical Results (2026-07-03, glm-5.2)

| Polarity | Kernel | LOC | TRACE | ALL_DONE | Violations |
|---|---|---|---|---|---|
| positive | `elementwise_add_pipeline` | 102 | 56 | True | 0 |
| positive | `int8_gemm` (deepseek_v4) | 176 | 3 | True | 0 |
| positive | `flash_attn_bhsd` | 260 | 24 | True | 0 |
| positive | `gemm_v0_pipeline` | 80 | 0 | True | 0 (barrier-only, no flag ops) |
| negative | `elementwise_add_eventid_bug` | 102 | 12 | False | 3 (R12 ×2 + DEADLOCK) |

Negative-case `elementwise_add_eventid_bug` was constructed by flipping
one event id (`T.set_flag("mte2","v",0)` → `99`). glm-5.2 translated it
faithfully (keeping `99`), and v2 reported:
- `R12 @ L21` — `mte2→v eid=99`: 1 set, 0 wait (orphan set)
- `R12 @ L33` — `mte2→v eid=0`: 2 wait, 1 set (starved wait)
- `DEADLOCK` — 6 VEC actors stuck at `wait_flag(...,eid=0)`

The three violations cross-confirm and pinpoint the bug precisely.

## Coverage Gaps

`tests/fixtures/dsl/` (32) covers ~58% of the 64 flag-using kernels in
tilelang-ascend `examples/`. Uncovered clusters worth following up:

- `pipeline/` (only `gemm_v0_pipeline` covered; `sparse_flash_attn_gqa_pipeline` remains)
- `grouped_gemm/` (3 kernels, none covered)
- `group_norm/`, `fused_sigmoid_gating_delta_rule/`, `pad/example_broadcast_pipeline` (none covered)
- `causal_conv1d/causal_conv1d_pto` (PTO variant; only the non-PTO version is covered)

See `/tmp/agent_e2e_st/all_flag_kernels.txt` for the full list (regenerate
by re-running the grep in `WORKFLOW.md` if needed).
