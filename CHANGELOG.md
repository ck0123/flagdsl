# Changelog

## v2 active baseline (2026-07-02)

### Added
- Core-based simulator model for 1 CubeCore + 2 VectorCore per AICore.
- `ActorSpec`-driven actors such as `CUBE.MTE2`, `VEC0.VEC`, and `VEC1.MTE3`.
- Intra flag isolation by `(aicore_id, core_type, core_idx, src_unit, dst_unit, eid)`.
- `cross_flag mode=2` C->V broadcast and V->C collect semantics.
- `IssueOrderGate` to preserve same-core source issue order across pipe actors.
- `R12` intra flag count rule.
- `R14/R15` explicit scope/pipe legality rules.
- `R16` flag state and iter relation rule.
- 29 fixture pytest regression suite under `v2/tests/test_fixture_regression.py`.

### Changed
- Current entry point is `v2.runtime.runner.run_dsl(...)`.
- Runtime topology fields are now `cube_cores_per_aicore` and
  `vector_cores_per_aicore`.
- Legacy `scope="K"` is inferred by pipe but executes once to preserve old
  fixture behavior.

### Test Coverage
- `python3 -m pytest v2/tests -q` -> 46 passed.
- 29/29 `.flagdsl.py` fixtures pass with zero `R2/R12/R14/R15/R16/DEADLOCK`
  violations.

## 0.1.0 (2026-07-02)

### Added
- 13 rules across 4 layers (R1-R13)
- DSL with iter_ctx-aware event model (5-tuple: kind, args, scope, iter_ctx, line)
- Verifier with expression normalization (commutative ops: `pid+2 ≡ 2+pid`)
- 5 ping-pong pattern support in R1:
  - Same-iter pairing
  - Outer-set/inner-wait (broadcast)
  - Cross-iter prefetch (iter N set, iter N+1 wait)
  - Inner-set/outer-wait (post-loop drain)
  - Cross-iter overwrite (supersede unconsumed earlier set)
- R2 cross-scope count check with outer-set/inner-wait pattern support
- Public Python API: `flagdsl.check(orig, dsl) -> CheckResult`
- Agent-facing `SKILL.md` for opencode/claude-code integration
- `scripts/dsl_skeleton.py` AST-based DSL draft generator
- `scripts/eval_agent_rewrite.py` holdout evaluation harness
- `allowlist.yaml` YAML exception mechanism
- Symbolic eventIds support (`SHARED_QK_READY_BASE+j`, `pid+2`)

### Test Coverage
- 173/173 unit tests passing
- 28/28 real tilelang-ascend examples zero false positives
  - Simple (6 flag ops): matmul_add, gdn_chunk_cumsum
  - Medium (12-40): opt_gdn_chunk_h (28), opt_gdn_solve_tril (40)
  - Complex (22-48): sparse_flash_attn_pa (22), moe_token_permute_grad (48)
  - Very complex (73-179): flash_attn_bhsd_expert (73), xattention (179)
- 15 mutation smoke tests verifying rule recall
- 5 holdout files for agent accuracy evaluation
