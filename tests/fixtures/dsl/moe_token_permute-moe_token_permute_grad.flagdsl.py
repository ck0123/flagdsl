from v2.runtime.builtins import *
import math

CAL_DTYPE = 'float32'
CAST_LOW2HIGH = 'CAST_NONE'
CAST_HIGH2LOW = 'CAST_RINT'
idx_ub = DUMMY
def _build_gather_reduce_kernel_cast_group_pipelined(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, TILE_H, HALF_H, BATCH_T, n_batches, dtype, idx_dtype):
    stages = 2
    def _build(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, TILE_H, HALF_H, BATCH_T, n_batches, dtype, idx_dtype, stages):
        def moe_token_permute_grad(perm_grad_gm, sorted_idx_gm, input_grad_gm):
            cid, vid = 0, 0
            h_off = vid * HALF_H
            with SCOPE('V'):
                for batch_id in SERIAL(n_batches):
                    batch_base = cid * tokens_per_core + batch_id * BATCH_T
                    SET_FLAG('mte2', 'v', 10)
                    WAIT_FLAG('mte2', 'v', 10)
                    SET_FLAG('v', 'mte2', 0)
                    SET_FLAG('v', 'mte2', 1)
                    SET_FLAG('mte3', 'v', 0)
                    if BATCH_T > 0:
                        WAIT_FLAG('v', 'mte2', 0)
                        for lane in SERIAL(topK):
                            src_p = idx_ub[0, lane]
                        SET_FLAG('mte2', 'v', 0)
                    for ti in SERIAL(BATCH_T):
                        cur_stage = ti % stages
                        nxt_stage = (ti + 1) % stages
                        cur_i_tok = batch_base + ti
                        if ti + 1 < BATCH_T:
                            WAIT_FLAG('v', 'mte2', nxt_stage)
                            nxt_tk_off = (ti + 1) * topK
                            for lane in SERIAL(topK):
                                src_n = idx_ub[0, nxt_tk_off + lane]
                            SET_FLAG('mte2', 'v', nxt_stage)
                        WAIT_FLAG('mte2', 'v', cur_stage)
                        pass  # stripped: T.tile.fill(acc_buf, 0.0)
                        for lane in SERIAL(topK):
                            pass  # stripped: T.tile.cast(row_f32, row_tmp, CAST_LOW2HIGH, HALF_H)
                            pass  # stripped: T.tile.add(acc_buf, acc_buf, row_f32)
                        SET_FLAG('v', 'mte2', cur_stage)
                        WAIT_FLAG('mte3', 'v', 0)
                        pass  # stripped: T.tile.cast(out_buf, acc_buf, CAST_HIGH2LOW, HALF_H)
                        SET_FLAG('v', 'mte3', 0)
                        WAIT_FLAG('v', 'mte3', 0)
                        if cur_i_tok < num_tokens:
                            pass
                        SET_FLAG('mte3', 'v', 0)
                    WAIT_FLAG('v', 'mte2', 0)
                    WAIT_FLAG('v', 'mte2', 1)
                    WAIT_FLAG('mte3', 'v', 0)
        moe_token_permute_grad(DUMMY, DUMMY, DUMMY)  # auto-invoke to trigger flag recording
    _build(
        num_tokens, topK, hidden_size, E, padded_E, actual_cores,
        tokens_per_core, TILE_H, HALF_H, BATCH_T, n_batches, dtype,
        idx_dtype, stages,
    )
def _build_gather_reduce_kernel_cast_pipelined(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, TILE_H, HALF_H, BATCH_T, n_batches, dtype, idx_dtype):
    stages = 8
    total_iters_per_batch = BATCH_T * topK
    def _build(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, TILE_H, HALF_H, BATCH_T, n_batches, dtype, idx_dtype, stages, total_iters_per_batch):
        def moe_token_permute_grad(perm_grad_gm, sorted_idx_gm, input_grad_gm):
            cid, vid = 0, 0
            h_off = vid * HALF_H
            with SCOPE('V'):
                for batch_id in SERIAL(n_batches):
                    batch_base = cid * tokens_per_core + batch_id * BATCH_T
                    SET_FLAG('mte2', 'v', 10)
                    WAIT_FLAG('mte2', 'v', 10)
                    SET_FLAG('v', 'mte2', 0)
                    SET_FLAG('v', 'mte2', 1)
                    SET_FLAG('v', 'mte2', 2)
                    SET_FLAG('v', 'mte2', 3)
                    SET_FLAG('v', 'mte2', 4)
                    SET_FLAG('v', 'mte2', 5)
                    SET_FLAG('v', 'mte2', 6)
                    SET_FLAG('v', 'mte2', 7)
                    SET_FLAG('mte3', 'v', 0)
                    for i in SERIAL(stages - 1):
                        if i < total_iters_per_batch:
                            WAIT_FLAG('v', 'mte2', i)
                            src_p = idx_ub[0, i]
                            SET_FLAG('mte2', 'v', i)
                    for it in SERIAL(total_iters_per_batch):
                        cur_stage = it % stages
                        cur_token = it // topK
                        cur_lane = it % topK
                        cur_i_tok = batch_base + cur_token
                        next_it = it + stages - 1
                        next_stage = next_it % stages
                        if next_it < total_iters_per_batch:
                            WAIT_FLAG('v', 'mte2', next_stage)
                            src_n = idx_ub[0, next_it]
                            SET_FLAG('mte2', 'v', next_stage)
                        WAIT_FLAG('mte2', 'v', cur_stage)
                        if cur_lane == 0:
                            pass  # stripped: T.tile.fill(acc_buf, 0.0)
                        pass  # stripped: T.tile.cast(row_f32, row_tmp, CAST_LOW2HIGH, HALF_H)
                        pass  # stripped: T.tile.add(acc_buf, acc_buf, row_f32)
                        SET_FLAG('v', 'mte2', cur_stage)
                        if cur_lane == topK - 1:
                            WAIT_FLAG('mte3', 'v', 0)
                            pass  # stripped: T.tile.cast(out_buf, acc_buf, CAST_HIGH2LOW, HALF_H)
                            SET_FLAG('v', 'mte3', 0)
                            WAIT_FLAG('v', 'mte3', 0)
                            if cur_i_tok < num_tokens:
                                pass
                            SET_FLAG('mte3', 'v', 0)
                    WAIT_FLAG('v', 'mte2', 0)
                    WAIT_FLAG('v', 'mte2', 1)
                    WAIT_FLAG('v', 'mte2', 2)
                    WAIT_FLAG('v', 'mte2', 3)
                    WAIT_FLAG('v', 'mte2', 4)
                    WAIT_FLAG('v', 'mte2', 5)
                    WAIT_FLAG('v', 'mte2', 6)
                    WAIT_FLAG('v', 'mte2', 7)
                    WAIT_FLAG('mte3', 'v', 0)
        moe_token_permute_grad(DUMMY, DUMMY, DUMMY)  # auto-invoke to trigger flag recording
    _build(
        num_tokens, topK, hidden_size, E, padded_E, actual_cores,
        tokens_per_core, TILE_H, HALF_H, BATCH_T, n_batches, dtype,
        idx_dtype, stages, total_iters_per_batch,
    )
def _build_gather_reduce_kernel_cast(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, n_htiles, TILE_H, BATCH_T, n_batches, dtype, idx_dtype):
    HALF_H = TILE_H // 2
    dtype_bytes = 4 if dtype in ('float32', 'float') else 2
    ALIGN_BYTES = 32
    if HALF_H * dtype_bytes >= ALIGN_BYTES:
        LANES_PER_ITER = min(8, topK)
    else:
        LANES_PER_ITER = 1
    n_iters = topK // LANES_PER_ITER
    rem = topK % LANES_PER_ITER
    def _build(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, n_htiles, TILE_H, HALF_H, BATCH_T, n_batches, dtype, idx_dtype, LANES_PER_ITER, n_iters, rem):
        def moe_token_permute_grad(perm_grad_gm, sorted_idx_gm, input_grad_gm):
            cid, vid = 0, 0
            with SCOPE('V'):
                for batch_id in SERIAL(n_batches):
                    batch_base = cid * tokens_per_core + batch_id * BATCH_T
                    BARRIER_ALL()
                    for ti in SERIAL(BATCH_T):
                        i = batch_base + ti
                        if i < num_tokens:
                            for ht in SERIAL(n_htiles):
                                h_off = ht * TILE_H + vid * HALF_H
                                tk_off = ti * topK
                                pass  # stripped: T.tile.fill(acc_buf, 0.0)
                                for jj in SERIAL(n_iters):
                                    base = jj * LANES_PER_ITER
                                    for lane in SERIAL(LANES_PER_ITER):
                                        src = idx_ub[0, tk_off + base + lane]
                                    BARRIER_ALL()
                                    for lane in SERIAL(LANES_PER_ITER):
                                        pass  # stripped: T.tile.cast(row_f32, row_tmp, CAST_LOW2HIGH, HALF_H)
                                        pass  # stripped: T.tile.add(acc_buf, acc_buf, row_f32)
                                if rem > 0:
                                    base = n_iters * LANES_PER_ITER
                                    for lane in SERIAL(rem):
                                        src = idx_ub[0, tk_off + base + lane]
                                    BARRIER_ALL()
                                    for lane in SERIAL(rem):
                                        pass  # stripped: T.tile.cast(row_f32, row_tmp, CAST_LOW2HIGH, HALF_H)
                                        pass  # stripped: T.tile.add(acc_buf, acc_buf, row_f32)
                                BARRIER_ALL()
                                pass  # stripped: T.tile.cast(out_buf, acc_buf, CAST_HIGH2LOW, HALF_H)
                                PIPE_BARRIER('v')
                                PIPE_BARRIER('mte3')
        moe_token_permute_grad(DUMMY, DUMMY, DUMMY)  # auto-invoke to trigger flag recording
    _build(
        num_tokens, topK, hidden_size, E, padded_E, actual_cores,
        tokens_per_core, n_htiles, TILE_H, HALF_H, BATCH_T, n_batches,
        dtype, idx_dtype, LANES_PER_ITER, n_iters, rem,
    )
def _build_gather_reduce_kernel_nocast(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, n_htiles, TILE_H, BATCH_T, n_batches, dtype, idx_dtype):
    def _build(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, n_htiles, TILE_H, BATCH_T, n_batches, dtype, idx_dtype):
        def moe_token_permute_grad(perm_grad_gm, sorted_idx_gm, input_grad_gm):
            cid, vid = 0, 0
            for batch_id in SERIAL(n_batches):
                batch_base = cid * tokens_per_core + batch_id * BATCH_T
                for ti in SERIAL(BATCH_T):
                    i = batch_base + ti
                    if i < num_tokens:
                        for ht in SERIAL(n_htiles):
                            h_off = ht * TILE_H
                            tk_off = ti * topK
                            pass  # stripped: T.tile.fill(acc_buf, 0.0)
                            n_triples = topK // 3
                            remainder = topK % 3
                            for j3 in SERIAL(n_triples):
                                j = j3 * 3
                                src_a = idx_ub[0, tk_off + j]
                                src_b = idx_ub[0, tk_off + j + 1]
                                src_c = idx_ub[0, tk_off + j + 2]
                                pass  # stripped: T.tile.add(acc_buf, acc_buf, row_buf0)
                                pass  # stripped: T.tile.add(acc_buf, acc_buf, row_buf1)
                                pass  # stripped: T.tile.add(acc_buf, acc_buf, row_buf2)
                            if remainder == 2:
                                base = n_triples * 3
                                src_a = idx_ub[0, tk_off + base]
                                src_b = idx_ub[0, tk_off + base + 1]
                                pass  # stripped: T.tile.add(acc_buf, acc_buf, row_buf0)
                                pass  # stripped: T.tile.add(acc_buf, acc_buf, row_buf1)
                            if remainder == 1:
                                src_last = idx_ub[0, tk_off + topK - 1]
                                pass  # stripped: T.tile.add(acc_buf, acc_buf, row_buf0)
        moe_token_permute_grad(DUMMY, DUMMY, DUMMY)  # auto-invoke to trigger flag recording
    _build(
        num_tokens, topK, hidden_size, E, padded_E, actual_cores,
        tokens_per_core, n_htiles, TILE_H, BATCH_T, n_batches, dtype,
        idx_dtype,
    )
def _compile_gather_reduce(num_tokens, topK, hidden_size, E, NUM_CORES, TILE_H, dtype, idx_dtype):
    ALIGN_BYTES = 32
    dtype_bytes = 4 if dtype in ('float32', 'float') else 2
    align_elems = ALIGN_BYTES // dtype_bytes
    if TILE_H is None:
        for candidate in [hidden_size, 4096 // dtype_bytes, 2048 // dtype_bytes, 1024, 512, align_elems]:
            if candidate > 0 and candidate >= align_elems and (hidden_size % candidate == 0):
                TILE_H = candidate
    n_htiles = int(hidden_size // TILE_H)
    actual_cores = int(min(NUM_CORES, max(1, num_tokens)))
    tokens_per_core = int(math.ceil(num_tokens / actual_cores))
    padded_E = int(actual_cores * tokens_per_core * topK)
    HALF_H_candidate = hidden_size // 2 if hidden_size % 2 == 0 else 0
    is_cast_path = dtype != CAL_DTYPE
    single_htile = hidden_size == TILE_H
    half_aligned = HALF_H_candidate > 0 and HALF_H_candidate * 2 == TILE_H and (HALF_H_candidate * dtype_bytes >= ALIGN_BYTES)
    pipelined_eligible = is_cast_path and single_htile and half_aligned
    use_group_pipelined = pipelined_eligible and topK == 8
    use_lane_pipelined = pipelined_eligible and topK <= 8 and (not use_group_pipelined)
    if use_group_pipelined:
        HALF_H = HALF_H_candidate
        BATCH_T = min(tokens_per_core, max(1, 4096 // (topK * 10)))
        BATCH_T = 1
        n_batches = int(math.ceil(tokens_per_core / BATCH_T))
        kernel = _build_gather_reduce_kernel_cast_group_pipelined(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, TILE_H, HALF_H, BATCH_T, n_batches, dtype, idx_dtype)
    else:
        if use_lane_pipelined:
            HALF_H = HALF_H_candidate
            BATCH_T = min(tokens_per_core, max(1, 4096 // (topK * 10)))
            BATCH_T = 1
            n_batches = int(math.ceil(tokens_per_core / BATCH_T))
            kernel = _build_gather_reduce_kernel_cast_pipelined(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, TILE_H, HALF_H, BATCH_T, n_batches, dtype, idx_dtype)
        else:
            BATCH_T = min(tokens_per_core, max(1, 4096 // (topK * 10)))
            BATCH_T = 1
            n_batches = int(math.ceil(tokens_per_core / BATCH_T))
            if dtype != CAL_DTYPE:
                kernel = _build_gather_reduce_kernel_cast(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, n_htiles, TILE_H, BATCH_T, n_batches, dtype, idx_dtype)
            else:
                kernel = _build_gather_reduce_kernel_nocast(num_tokens, topK, hidden_size, E, padded_E, actual_cores, tokens_per_core, n_htiles, TILE_H, BATCH_T, n_batches, dtype, idx_dtype)
def test_permute_grad_parameterized(pt_dtype, tl_dtype_str):
    pass  # stripped: print(f"\n{'=' * 65}")
    pass  # stripped: print(f'Testing MoeTokenPermuteGrad, dtype: {tl_dtype_str.up
    pass  # stripped: print(f"{'=' * 65}")
    pass  # stripped: torch.manual_seed(42)
    num_tokens = 16
    hidden_size = 16
    topk = 4
    num_experts = 4
    all_passed = True
    pass  # stripped: print('>>> Test case 1: Standard Backward gradient alignment
    pass  # stripped: npu_permuted.backward(grad_permuted_tokens)
    npu_input_grad = tokens.grad.clone()
    pass  # stripped: tokens.grad.zero_()
    tl_grad_op = MoeTokenPermuteGrad(num_tokens=num_tokens, topK=topk, hidden_size=hidden_size, num_experts=num_experts, dtype=tl_dtype_str)
    tl_input_grad = tl_grad_op(grad_permuted_tokens, npu_sorted_idx)
    pass  # stripped: torch.npu.synchronize()
    pass  # stripped: torch.testing.assert_close(tl_input_grad, npu_input_grad)
    pass  # stripped: print(f'    [PASS] {tl_dtype_str.upper()} Standard Backward 
    pass  # stripped: print(f'    [FAILED] {tl_dtype_str.upper()} Standard Backwar
    all_passed = False
    pass  # stripped: print('\n>>> Test case 2: Clip Backward gradient alignment t
    num_out_tokens = 10
    pass  # stripped: npu_permuted_clip.backward(grad_permuted_clip)
    npu_input_grad_clip = tokens_clip.grad.clone()
    tl_grad_op_clip = MoeTokenPermuteGrad(num_tokens=num_tokens, topK=topk, hidden_size=hidden_size, num_experts=num_experts, num_out_tokens=num_out_tokens, dtype=tl_dtype_str)
    tl_input_grad_clip = tl_grad_op_clip(grad_permuted_clip, npu_sorted_idx_clip)
    pass  # stripped: torch.npu.synchronize()
    pass  # stripped: torch.testing.assert_close(tl_input_grad_clip, npu_input_gra
    pass  # stripped: print(f'    [PASS] {tl_dtype_str.upper()} Clip truncation Ba
    pass  # stripped: print(f'    [FAILED] {tl_dtype_str.upper()} Clip truncation 
    all_passed = False
def test_permute_grad():
    overall_passed = True
    for (pt_type, tl_type_str) in dtypes_to_test:
        passed = test_permute_grad_parameterized(pt_dtype=pt_type, tl_dtype_str=tl_type_str)
        if not passed:
            overall_passed = False
    pass  # stripped: print(f"\n{'=' * 65}")
    if overall_passed:
        pass  # stripped: print('Test passed!')
    else:
        pass  # stripped: print('Test failed! The precision is not correct!')
    pass  # stripped: print(f"{'=' * 65}")


_compile_gather_reduce(1, 8, 64, 4, 1, 64, 'float16', 'int32')
