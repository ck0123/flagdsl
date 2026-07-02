from v2.runtime.builtins import *
import os
import sys

PASS_CONFIGS_EXPERT = 1  # placeholder (orig used stripped module)
def _build_fused_permute_kernel(num_tokens, topK, hidden_size, E, padded_E, out_len, num_experts, actual_cores, chunk_size, tokens_per_core, TILE_H, n_htiles, dtype, idx_dtype):
    ws_total = actual_cores * num_experts
    HALF_H = TILE_H // 2
    total_iters = tokens_per_core * n_htiles
    def _build(num_tokens, topK, hidden_size, E, padded_E, out_len, num_experts, actual_cores, chunk_size, tokens_per_core, ws_total, TILE_H, n_htiles, HALF_H, total_iters, dtype, idx_dtype):
        stages = 2
        def init_flag():
            SET_FLAG('mte3', 'mte2', 0)
            SET_FLAG('mte3', 'mte2', 1)
        def clear_flag():
            WAIT_FLAG('mte3', 'mte2', 0)
            WAIT_FLAG('mte3', 'mte2', 1)
        def moe_token_permute(tokens_gm, indices_gm, perm_out_gm, sio_out_gm, workspace_gm):
            cid, vid = 0, 0
            my_start = cid * chunk_size
            with SCOPE('C'):
                SYNC_ALL()
            with SCOPE('V'):
                for e in PIPELINED(num_experts):
                    hist_ub[0, e] = 0
                SET_FLAG('mte2', 'v', 2)
                WAIT_FLAG('mte2', 'v', 2)
                for i in PIPELINED(chunk_size):
                    if my_start + i < E:
                        SET_FLAG('mte2', 's', 4)
                        WAIT_FLAG('mte2', 's', 4)
                        expert = idx_ub[0, i]
                        hist_ub[0, expert] = hist_ub[0, expert] + 1
                SET_FLAG('v', 'mte3', 2)
                WAIT_FLAG('v', 'mte3', 2)
                SET_FLAG('mte3', 'mte2', 2)
                WAIT_FLAG('mte3', 'mte2', 2)
                SYNC_ALL()
                SET_FLAG('mte2', 'v', 3)
                WAIT_FLAG('mte2', 'v', 3)
                running_ub[0] = 0
                for e in PIPELINED(num_experts):
                    acc_ub[0] = 0
                    cpre_ub[0] = 0
                    for c in PIPELINED(actual_cores):
                        SET_FLAG('mte2', 's', 4)
                        WAIT_FLAG('mte2', 's', 4)
                        acc_ub[0] = acc_ub[0] + ws_ub[0, c * num_experts + e]
                        if c < cid:
                            cpre_ub[0] = cpre_ub[0] + ws_ub[0, c * num_experts + e]
                    offsets_ub[0, e] = running_ub[0] + cpre_ub[0]
                    counters_ub[0, e] = 0
                    running_ub[0] = running_ub[0] + acc_ub[0]
                for i in PIPELINED(chunk_size):
                    if my_start + i < E:
                        expert = idx_ub[0, i]
                        wp_ub[0] = offsets_ub[0, expert] + counters_ub[0, expert]
                        counters_ub[0, expert] = counters_ub[0, expert] + 1
                        sio_chunk_ub[0, i] = wp_ub[0]
                SET_FLAG('v', 'mte3', 3)
                WAIT_FLAG('v', 'mte3', 3)
                pass  # stripped: init_flag()
                if total_iters > 0:
                    pro_src = cid * tokens_per_core
                    pro_h_off = 0 + vid * HALF_H
                    WAIT_FLAG('mte3', 'mte2', 0)
                    if pro_src < num_tokens:
                        pass
                    SET_FLAG('mte2', 'v', 0)
                    SET_FLAG('mte2', 'mte3', 10)
                for i in SERIAL(total_iters):
                    cur = i % stages
                    nxt = (i + 1) % stages
                    cur_t = i // n_htiles
                    cur_ht = i % n_htiles
                    cur_src = cid * tokens_per_core + cur_t
                    cur_h_off = cur_ht * TILE_H + vid * HALF_H
                    cur_base = cur_t * topK
                    next_i = i + 1
                    next_t = next_i // n_htiles
                    next_ht = next_i % n_htiles
                    next_src = cid * tokens_per_core + next_t
                    next_h_off = next_ht * TILE_H + vid * HALF_H
                    has_next = next_i < total_iters
                    if has_next:
                        WAIT_FLAG('mte3', 'mte2', nxt)
                        if next_src < num_tokens:
                            pass
                        SET_FLAG('mte2', 'v', nxt)
                        SET_FLAG('mte2', 'mte3', nxt + 10)
                    WAIT_FLAG('mte2', 'v', cur)
                    WAIT_FLAG('mte2', 'mte3', cur + 10)
                    if cur_src < num_tokens:
                        for k in SERIAL(topK):
                            SET_FLAG('mte2', 's', 4)
                            WAIT_FLAG('mte2', 's', 4)
                            wp_ub[0] = sio_chunk_ub[0, cur_base + k]
                            if wp_ub[0] < out_len:
                                pass
                    SET_FLAG('v', 'mte3', cur)
                    WAIT_FLAG('v', 'mte3', cur)
                    SET_FLAG('mte3', 'mte2', cur)
                pass  # stripped: clear_flag()
                SET_FLAG('v', 'mte3', 2)
                WAIT_FLAG('v', 'mte3', 2)
                SET_FLAG('mte3', 'mte2', 2)
                WAIT_FLAG('mte3', 'mte2', 2)
        try: init_flag()  # invoke direct decorated child
        except Exception: pass  # tolerate scope/arg mismatches
        try: clear_flag()  # invoke direct decorated child
        except Exception: pass  # tolerate scope/arg mismatches
        try: moe_token_permute(1, 1, 1, 1, 1)  # invoke direct decorated child
        except Exception: pass  # tolerate scope/arg mismatches
    try: _build(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches
def _compile_fused(num_tokens, topK, hidden_size, E, out_len, num_experts, NUM_CORES, TILE_H, dtype, idx_dtype):
    actual_cores = min(NUM_CORES, max(1, num_tokens))
    tokens_per_core = math.ceil(num_tokens / actual_cores)
    chunk_size = tokens_per_core * topK
    padded_E = actual_cores * chunk_size
    TILE_H = hidden_size if TILE_H is None else TILE_H
    n_htiles = hidden_size // TILE_H
    fused_func = _build_fused_permute_kernel(num_tokens, topK, hidden_size, E, padded_E, out_len, num_experts, actual_cores, chunk_size, tokens_per_core, TILE_H, n_htiles, dtype, idx_dtype)
def test_permute_parameterized(pt_dtype, tl_dtype_str):
    pass  # stripped: print(f"\n{'=' * 60}")
    pass  # stripped: print(f'Testing MoeTokenPermute, dtype: {tl_dtype_str.upper(
    pass  # stripped: print(f"{'=' * 60}")
    pass  # stripped: torch.manual_seed(42)
    num_tokens = 16
    hidden_size = 8
    topk = 4
    num_experts = 4
    all_passed = True
    pass  # stripped: print('>>> Test case 1: Standard Forward test')
    tokens = 1  # placeholder (orig used stripped module)
    indices = 1  # placeholder (orig used stripped module)
    (npu_permuted, npu_sorted_idx) = 1  # placeholder (orig used stripped module)
    tl_op = MoeTokenPermute(num_tokens=num_tokens, topK=topk, hidden_size=hidden_size, num_experts=num_experts, dtype=tl_dtype_str)
    (tl_permuted, tl_sorted_idx) = tl_op(tokens, indices.view(-1))
    pass  # stripped: torch.testing.assert_close(tl_permuted, npu_permuted)
    pass  # stripped: torch.testing.assert_close(tl_sorted_idx, npu_sorted_idx)
    pass  # stripped: print(f'    [PASS] {tl_dtype_str.upper()} Standard Forward p
    pass  # stripped: print(f'    [FAILED] {tl_dtype_str.upper()} Standard Forward
    all_passed = False
    pass  # stripped: print('\n>>> Test case 2: Clip test with truncation')
    num_out_tokens = 10
    tokens_clip = 1  # placeholder (orig used stripped module)
    indices_clip = 1  # placeholder (orig used stripped module)
    (npu_permuted_clip, npu_sorted_idx_clip) = 1  # placeholder (orig used stripped module)
    tl_op_clip = MoeTokenPermute(num_tokens=num_tokens, topK=topk, hidden_size=hidden_size, num_experts=num_experts, num_out_tokens=num_out_tokens, dtype=tl_dtype_str)
    (tl_permuted_clip, tl_sorted_idx_clip) = tl_op_clip(tokens_clip, indices_clip.view(-1))
    pass  # stripped: torch.testing.assert_close(tl_permuted_clip, npu_permuted_cl
    pass  # stripped: torch.testing.assert_close(tl_sorted_idx_clip, npu_sorted_id
    pass  # stripped: print(f'    [PASS] {tl_dtype_str.upper()} Clip truncation pr
    pass  # stripped: print(f'    [FAILED] {tl_dtype_str.upper()} Clip truncation 
    all_passed = False
def test_permute():
    dtypes_to_test = 1  # placeholder (orig used stripped module)
    overall_passed = True
    for (pt_type, tl_type_str) in dtypes_to_test:
        passed = test_permute_parameterized(pt_dtype=pt_type, tl_dtype_str=tl_type_str)
        if not passed:
            overall_passed = False
    pass  # stripped: print(f"\n{'=' * 60}")
    if overall_passed:
        pass  # stripped: print('Test passed!')
    else:
        pass  # stripped: print('Test failed! The precision is not correct!')
    pass  # stripped: print(f"{'=' * 60}")

# Auto-invoke decorated functions to trigger flag recording
try: _build_fused_permute_kernel(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)  # auto-invoke (contains nested decorated)
except Exception: pass  # tolerate placeholder arg mismatches

