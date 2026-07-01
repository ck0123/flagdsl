# Changelog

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
