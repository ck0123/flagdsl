from v2.runtime.builtins import *

pass  # stripped: tilelang.disable_cache()
def block_sparse_mqa_attn_return_logits(seq_len, seq_len_kv, kv_block_size, topk, heads, index_dim, block_N, num_stages, threads, num_pairs):
    dtype = 'float16'
    accum_dtype = 'float32'
    index_dtype = 'int32'
    num_tokens_per_kernel = 2 * num_pairs
    grid_size = CEILDIV(seq_len, num_tokens_per_kernel)
    index_q_shape = [seq_len, heads, index_dim]
    index_k_shape = [seq_len_kv, index_dim]
    logits_shape = [seq_len, topk, kv_block_size]
    H_per_block = heads
    topk_groups = topk // 4
    SIG_Q_L1 = 0
    SIG_K_L1_0 = 1
    SIG_K_L1_1 = 2
    SIG_L0AB_0 = 0
    SIG_L0AB_1 = 1
    SIG_L0C_0 = 0
    SIG_L0C_1 = 1
    SIG_S_UB = 0
    SIG_W_UB = 1
    SIG_LOGITS = 0
    CROSS_FLAG_C2V_0 = 0
    CROSS_FLAG_C2V_1 = 1
    def kernel(IndexQ, IndexK, TopKBlockIndex, Logits, Weights, CuSeqLenKS, CuSeqLenKE, workspace_1):
        cid, vid = 0, 0
        bx, by = 0, 0
        with SCOPE('C'):
            SET_FLAG('MTE1', 'MTE2', SIG_Q_L1)
            SET_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
            SET_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
            SET_FLAG('M', 'MTE1', SIG_L0AB_0)
            SET_FLAG('M', 'MTE1', SIG_L0AB_1)
            SET_FLAG('FIX', 'M', SIG_L0C_0)
            SET_FLAG('FIX', 'M', SIG_L0C_1)
            for pair_i in SERIAL(num_pairs):
                for n_outer in SERIAL(topk_groups):
                    n_i0 = n_outer * 4 + 0
                    n_i1 = n_outer * 4 + 1
                    n_i2 = n_outer * 4 + 2
                    n_i3 = n_outer * 4 + 3
                    t_a = pair_i * 2
                    token_a = bx * num_tokens_per_kernel + t_a
                    if token_a < seq_len:
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB_0)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_Q_L1)
                        SET_FLAG('MTE2', 'MTE1', SIG_Q_L1)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_Q_L1)
                        SET_FLAG('MTE1', 'MTE2', SIG_Q_L1)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
                        SET_FLAG('MTE1', 'M', SIG_L0AB_0)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB_1)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
                        SET_FLAG('MTE1', 'M', SIG_L0AB_1)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB_0)
                        WAIT_FLAG('FIX', 'M', SIG_L0C_0)
                        SET_FLAG('M', 'MTE1', SIG_L0AB_0)
                        SET_FLAG('M', 'FIX', SIG_L0C_0)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB_0)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
                        SET_FLAG('MTE1', 'M', SIG_L0AB_0)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB_1)
                        WAIT_FLAG('FIX', 'M', SIG_L0C_1)
                        SET_FLAG('M', 'MTE1', SIG_L0AB_1)
                        SET_FLAG('M', 'FIX', SIG_L0C_1)
                        WAIT_FLAG('M', 'FIX', SIG_L0C_0)
                        SET_FLAG('FIX', 'M', SIG_L0C_0)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB_1)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
                        SET_FLAG('MTE1', 'M', SIG_L0AB_1)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB_0)
                        WAIT_FLAG('FIX', 'M', SIG_L0C_0)
                        SET_FLAG('M', 'MTE1', SIG_L0AB_0)
                        SET_FLAG('M', 'FIX', SIG_L0C_0)
                        WAIT_FLAG('M', 'FIX', SIG_L0C_1)
                        SET_FLAG('FIX', 'M', SIG_L0C_1)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB_1)
                        WAIT_FLAG('FIX', 'M', SIG_L0C_1)
                        SET_FLAG('M', 'MTE1', SIG_L0AB_1)
                        SET_FLAG('M', 'FIX', SIG_L0C_1)
                        WAIT_FLAG('M', 'FIX', SIG_L0C_0)
                        SET_FLAG('FIX', 'M', SIG_L0C_0)
                        WAIT_FLAG('M', 'FIX', SIG_L0C_1)
                        SET_FLAG('FIX', 'M', SIG_L0C_1)
                    t_b = pair_i * 2 + 1
                    token_b = bx * num_tokens_per_kernel + t_b
                    if token_b < seq_len:
                        n_i1 = n_outer * 4 + 1
                        n_i2 = n_outer * 4 + 2
                        n_i3 = n_outer * 4 + 3
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB_0)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_Q_L1)
                        SET_FLAG('MTE2', 'MTE1', SIG_Q_L1)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_Q_L1)
                        SET_FLAG('MTE1', 'MTE2', SIG_Q_L1)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
                        SET_FLAG('MTE1', 'M', SIG_L0AB_0)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB_1)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
                        SET_FLAG('MTE1', 'M', SIG_L0AB_1)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB_0)
                        WAIT_FLAG('FIX', 'M', SIG_L0C_0)
                        SET_FLAG('M', 'MTE1', SIG_L0AB_0)
                        SET_FLAG('M', 'FIX', SIG_L0C_0)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB_0)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
                        SET_FLAG('MTE1', 'M', SIG_L0AB_0)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB_1)
                        WAIT_FLAG('FIX', 'M', SIG_L0C_1)
                        SET_FLAG('M', 'MTE1', SIG_L0AB_1)
                        SET_FLAG('M', 'FIX', SIG_L0C_1)
                        WAIT_FLAG('M', 'FIX', SIG_L0C_0)
                        SET_FLAG('FIX', 'M', SIG_L0C_0)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB_1)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
                        SET_FLAG('MTE1', 'M', SIG_L0AB_1)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB_0)
                        WAIT_FLAG('FIX', 'M', SIG_L0C_0)
                        SET_FLAG('M', 'MTE1', SIG_L0AB_0)
                        SET_FLAG('M', 'FIX', SIG_L0C_0)
                        WAIT_FLAG('M', 'FIX', SIG_L0C_1)
                        SET_FLAG('FIX', 'M', SIG_L0C_1)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB_1)
                        WAIT_FLAG('FIX', 'M', SIG_L0C_1)
                        SET_FLAG('M', 'MTE1', SIG_L0AB_1)
                        SET_FLAG('M', 'FIX', SIG_L0C_1)
                        WAIT_FLAG('M', 'FIX', SIG_L0C_0)
                        SET_FLAG('FIX', 'M', SIG_L0C_0)
                        WAIT_FLAG('M', 'FIX', SIG_L0C_1)
                        SET_FLAG('FIX', 'M', SIG_L0C_1)
                    if n_outer % 2 == 0:
                        SET_CROSS_FLAG('FIX', CROSS_FLAG_C2V_0)
                    else:
                        SET_CROSS_FLAG('FIX', CROSS_FLAG_C2V_1)
            WAIT_FLAG('MTE1', 'MTE2', SIG_Q_L1)
            WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_0)
            WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1_1)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB_0)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB_1)
            WAIT_FLAG('FIX', 'M', SIG_L0C_0)
            WAIT_FLAG('FIX', 'M', SIG_L0C_1)
        kv = kv_block_size
        with SCOPE('V'):
            SET_FLAG('V', 'MTE2', SIG_S_UB)
            SET_FLAG('V', 'MTE2', SIG_W_UB)
            SET_FLAG('MTE3', 'V', SIG_LOGITS)
            for pair_i in SERIAL(num_pairs):
                for n_outer in SERIAL(topk_groups):
                    if n_outer % 2 == 0:
                        WAIT_CROSS_FLAG(CROSS_FLAG_C2V_0, 'MTE2')
                    else:
                        WAIT_CROSS_FLAG(CROSS_FLAG_C2V_1, 'MTE2')
                    t_a = pair_i * 2
                    token_idx = bx * num_tokens_per_kernel + t_a + by
                    if token_idx < seq_len:
                        n_i_base = n_outer * 4
                        WAIT_FLAG('V', 'MTE2', SIG_S_UB)
                        SET_FLAG('MTE2', 'V', SIG_S_UB)
                        WAIT_FLAG('MTE2', 'V', SIG_S_UB)
                        WAIT_FLAG('V', 'MTE2', SIG_W_UB)
                        SET_FLAG('MTE2', 'V', SIG_W_UB)
                        WAIT_FLAG('MTE2', 'V', SIG_W_UB)
                        PIPE_BARRIER('v')
                        SET_FLAG('V', 'MTE2', SIG_W_UB)
                        pass  # stripped: T.tile.relu(s_ub_4x, s_ub_4x)
                        pass  # stripped: T.tile.row_expand_mul(s_ub_4x, s_ub_4x, weights)
                        WAIT_FLAG('MTE3', 'V', SIG_LOGITS)
                        SET_FLAG('V', 'MTE2', SIG_S_UB)
                        n_i_0 = n_i_base + 0
                        n_i_1 = n_i_base + 1
                        n_i_2 = n_i_base + 2
                        n_i_3 = n_i_base + 3
                        pass  # stripped: T.tile.createvecindex(kvpi_a, TopKBlockIndex[token_idx, n_i_
                        pass  # stripped: T.tile.createvecindex(kvpi_b, TopKBlockIndex[token_idx, n_i_
                        pass  # stripped: T.tile.createvecindex(kvpi_c, TopKBlockIndex[token_idx, n_i_
                        pass  # stripped: T.tile.createvecindex(kvpi_d, TopKBlockIndex[token_idx, n_i_
                        PIPE_BARRIER('v')
                        cu_k_s_min = CuSeqLenKS[token_idx]
                        cu_k_e_max = CuSeqLenKE[token_idx]
                        pass  # stripped: T.tile.compare(mask1_ub, kvpf_4x, T.float32(cu_k_s_min), 'GE
                        pass  # stripped: T.tile.compare(mask2_ub, kvpf_4x, T.float32(cu_k_e_max), 'LT
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.bitwise_and(mask1_ub, mask1_ub, mask2_ub)
                        pass  # stripped: T.tile.select(logits_4x[0, :], mask1_ub, logits_4x[0, :], -T
                        SET_FLAG('V', 'MTE3', SIG_LOGITS)
                        WAIT_FLAG('V', 'MTE3', SIG_LOGITS)
                        SET_FLAG('MTE3', 'V', SIG_LOGITS)
            WAIT_FLAG('V', 'MTE2', SIG_S_UB)
            WAIT_FLAG('V', 'MTE2', SIG_W_UB)
            WAIT_FLAG('MTE3', 'V', SIG_LOGITS)
    kernel(DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY)  # auto-invoke to trigger flag recording
def ref_block_sparse_mqa_attn(q, k, topk_block_indices, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke):
    (seq_len, heads, index_dim) = q.shape
    seq_len_kv = k.shape[0]
    topk = topk_block_indices.shape[1]
    q = q.float()
    k = k.float()
    weights = weights.float()
    block_indices = block_indices.long()
    k_gathered = k[block_indices.view(-1)]
    k_gathered = k_gathered.view(seq_len, topk, kv_block_size, index_dim)
    weights_expanded = weights.unsqueeze(1).unsqueeze(2)
    scores = scores.relu() * weights_expanded
    logits = scores.sum(dim=-1)
    pos_out_of_bounds = block_indices >= seq_len_kv
    cu_seqlen_ks_exp = cu_seqlen_ks.unsqueeze(1).unsqueeze(2)
    cu_seqlen_ke_exp = cu_seqlen_ke.unsqueeze(1).unsqueeze(2)
    pos_invalid = (block_indices < cu_seqlen_ks_exp) | (block_indices >= cu_seqlen_ke_exp)
    invalid_mask = pos_out_of_bounds | pos_invalid
    logits = logits.masked_fill(invalid_mask, float('-inf'))
def test_block_sparse_mqa_attn(seq_len, seq_len_kv, heads, index_dim, kv_block_size, topk, dtype, num_pairs):
    kernel = block_sparse_mqa_attn_return_logits(seq_len=seq_len, seq_len_kv=seq_len_kv, kv_block_size=kv_block_size, topk=topk, heads=heads, index_dim=index_dim, num_pairs=num_pairs)
    pass  # stripped: print(kernel.get_kernel_source())
    cu_seqlen_ke = cu_seqlen_ke.clamp(max=seq_len_kv)
    max_block_id = seq_len_kv // kv_block_size
    pass  # stripped: torch.npu.synchronize()
    logits = kernel(q.npu(), k.npu(), topk_block_indices.npu(), weights.npu(), cu_seqlen_ks.npu(), cu_seqlen_ke.npu())
    pass  # stripped: torch.npu.synchronize()
    ref_logits = ref_block_sparse_mqa_attn(q, k, topk_block_indices, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke)
    pass  # stripped: torch.npu.synchronize()
    pass  # stripped: torch.testing.assert_close(ref_logits, logits, rtol=0.01, at
    pass  # stripped: print(f'Test passed! seq_len={seq_len}, seq_len_kv={seq_len_
    pass  # stripped: print(f'  Q shape: {q.shape}')
    pass  # stripped: print(f'  K shape: {k.shape}')
    pass  # stripped: print(f'  Logits shape: {logits.shape}')
    pass  # stripped: print(f'  kv_block_size: {kv_block_size}')


block_sparse_mqa_attn_return_logits(8, 8, 2, 4, 1, 1, 1, 1, 1, 1)
