from v2.runtime.builtins import *

pass  # stripped: tilelang.disable_cache()
def paged_block_sparse_mqa_attn_return_logits(batch, seq_len, num_phys_blocks, kv_block_size, topk, heads, index_dim, max_blocks, num_stages, threads):
    dtype = 'float16'
    accum_dtype = 'float32'
    index_dtype = 'int32'
    topk_groups = topk // 4
    total_tokens = batch * seq_len
    grid_size = batch * topk_groups
    index_q_shape = [total_tokens, heads, index_dim]
    topk_index_shape = [total_tokens, topk]
    logits_shape = [total_tokens, topk, kv_block_size]
    weights_shape = [total_tokens, heads]
    kv_cache_shape = [num_phys_blocks, kv_block_size, 1, index_dim]
    block_tables_shape = [batch, max_blocks]
    context_lens_shape = [batch]
    H_per_block = heads
    kv = kv_block_size
    SIG_Q_L1 = 0
    SIG_K_L1_0 = 1
    SIG_K_L1_1 = 2
    SIG_K_L1_2 = 3
    SIG_K_L1_3 = 4
    SIG_L0AB_0 = 0
    SIG_L0AB_1 = 1
    SIG_L0C_0 = 0
    SIG_L0C_1 = 1
    SIG_L0C_2 = 2
    SIG_L0C_3 = 3
    SIG_S_E = 0
    SIG_S_L = 1
    SIG_W_UB = 2
    SIG_LOGITS_E = 0
    SIG_LOGITS_L = 1
    FLAG_BLK0 = 0
    FLAG_BLK1 = 1
    FLAG_BLK2 = 2
    FLAG_BLK3 = 3
    def kernel(IndexQ, KvCache, TopKBlockIndex, Logits, Weights, ContextLens, BlockTables, ws_buf):
        cid, vid = 0, 0
        bx, by = 0, 0
        token = bx // topk_groups
        n_outer = bx - token * topk_groups
        n_i_base = n_outer * 4
        n_i0 = n_i_base + 0
        n_i1 = n_i_base + 1
        n_i2 = n_i_base + 2
        n_i3 = n_i_base + 3
        with SCOPE('C'):
            SET_FLAG('M', 'MTE1', SIG_L0AB_0)
            SET_FLAG('M', 'MTE1', SIG_L0AB_1)
            SET_FLAG('FIX', 'M', SIG_L0C_0)
            SET_FLAG('FIX', 'M', SIG_L0C_1)
            SET_FLAG('FIX', 'M', SIG_L0C_2)
            SET_FLAG('FIX', 'M', SIG_L0C_3)
            b = token // seq_len
            SET_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
            SET_FLAG('MTE2', 'MTE1', SIG_Q_L1)
            SET_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
            SET_FLAG('MTE2', 'MTE1', SIG_K_L1_2)
            SET_FLAG('MTE2', 'MTE1', SIG_K_L1_3)
            WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_0)
            WAIT_FLAG('MTE2', 'MTE1', SIG_Q_L1)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB_0)
            SET_FLAG('MTE1', 'M', SIG_L0AB_0)
            WAIT_FLAG('MTE1', 'M', SIG_L0AB_0)
            WAIT_FLAG('FIX', 'M', SIG_L0C_0)
            SET_FLAG('M', 'MTE1', SIG_L0AB_0)
            SET_FLAG('M', 'FIX', SIG_L0C_0)
            WAIT_FLAG('M', 'FIX', SIG_L0C_0)
            SET_FLAG('FIX', 'M', SIG_L0C_0)
            SET_CROSS_FLAG('FIX', FLAG_BLK0)
            WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_1)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB_1)
            SET_FLAG('MTE1', 'M', SIG_L0AB_1)
            WAIT_FLAG('MTE1', 'M', SIG_L0AB_1)
            WAIT_FLAG('FIX', 'M', SIG_L0C_1)
            SET_FLAG('M', 'MTE1', SIG_L0AB_1)
            SET_FLAG('M', 'FIX', SIG_L0C_1)
            WAIT_FLAG('M', 'FIX', SIG_L0C_1)
            SET_FLAG('FIX', 'M', SIG_L0C_1)
            SET_CROSS_FLAG('FIX', FLAG_BLK1)
            WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_2)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB_0)
            SET_FLAG('MTE1', 'M', SIG_L0AB_0)
            WAIT_FLAG('MTE1', 'M', SIG_L0AB_0)
            WAIT_FLAG('FIX', 'M', SIG_L0C_2)
            SET_FLAG('M', 'MTE1', SIG_L0AB_0)
            SET_FLAG('M', 'FIX', SIG_L0C_2)
            WAIT_FLAG('M', 'FIX', SIG_L0C_2)
            SET_FLAG('FIX', 'M', SIG_L0C_2)
            SET_CROSS_FLAG('FIX', FLAG_BLK2)
            WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1_3)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB_1)
            SET_FLAG('MTE1', 'M', SIG_L0AB_1)
            WAIT_FLAG('MTE1', 'M', SIG_L0AB_1)
            WAIT_FLAG('FIX', 'M', SIG_L0C_3)
            SET_FLAG('M', 'MTE1', SIG_L0AB_1)
            SET_FLAG('M', 'FIX', SIG_L0C_3)
            WAIT_FLAG('M', 'FIX', SIG_L0C_3)
            SET_FLAG('FIX', 'M', SIG_L0C_3)
            SET_CROSS_FLAG('FIX', FLAG_BLK3)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB_0)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB_1)
            WAIT_FLAG('FIX', 'M', SIG_L0C_0)
            WAIT_FLAG('FIX', 'M', SIG_L0C_1)
            WAIT_FLAG('FIX', 'M', SIG_L0C_2)
            WAIT_FLAG('FIX', 'M', SIG_L0C_3)
        with SCOPE('V'):
            SET_FLAG('V', 'MTE2', SIG_S_E)
            SET_FLAG('V', 'MTE2', SIG_S_L)
            SET_FLAG('V', 'MTE2', SIG_W_UB)
            SET_FLAG('MTE3', 'V', SIG_LOGITS_E)
            SET_FLAG('MTE3', 'V', SIG_LOGITS_L)
            if token < total_tokens:
                b_v = token // seq_len
                cu_k_e_max = ContextLens[b_v]
                WAIT_FLAG('V', 'MTE2', SIG_W_UB)
                SET_FLAG('MTE2', 'V', SIG_W_UB)
                WAIT_FLAG('MTE2', 'V', SIG_W_UB)
                PIPE_BARRIER('v')
                SET_FLAG('V', 'MTE2', SIG_W_UB)
                early_flag = FLAG_BLK0 + by
                early_n_i = n_i_base + by
                early_ws_slot = by
                WAIT_CROSS_FLAG(early_flag, 'MTE2')
                WAIT_CROSS_FLAG(FLAG_BLK1, 'MTE2')
                WAIT_FLAG('V', 'MTE2', SIG_S_E)
                SET_FLAG('MTE2', 'V', SIG_S_E)
                WAIT_FLAG('MTE2', 'V', SIG_S_E)
                pass  # stripped: T.tile.relu(s_ub_e, s_ub_e)
                pass  # stripped: T.tile.row_expand_mul(s_ub_e, s_ub_e, weights)
                WAIT_FLAG('MTE3', 'V', SIG_LOGITS_E)
                SET_FLAG('V', 'MTE2', SIG_S_E)
                e_block_start = TopKBlockIndex[token, early_n_i] * kv
                e_valid = cu_k_e_max - e_block_start
                for i in SERIAL(kv):
                    if 0:
                        logits_e[0, i] = 0
                late_flag = FLAG_BLK0 + 2 + by
                late_n_i = n_i_base + 2 + by
                late_ws_slot = 2 + by
                WAIT_CROSS_FLAG(late_flag, 'MTE2')
                WAIT_CROSS_FLAG(FLAG_BLK3, 'MTE2')
                WAIT_FLAG('V', 'MTE2', SIG_S_L)
                SET_FLAG('MTE2', 'V', SIG_S_L)
                SET_FLAG('V', 'MTE3', SIG_LOGITS_E)
                WAIT_FLAG('V', 'MTE3', SIG_LOGITS_E)
                SET_FLAG('MTE3', 'V', SIG_LOGITS_E)
                WAIT_FLAG('MTE2', 'V', SIG_S_L)
                pass  # stripped: T.tile.relu(s_ub_l, s_ub_l)
                pass  # stripped: T.tile.row_expand_mul(s_ub_l, s_ub_l, weights)
                WAIT_FLAG('MTE3', 'V', SIG_LOGITS_L)
                SET_FLAG('V', 'MTE2', SIG_S_L)
                l_block_start = TopKBlockIndex[token, late_n_i] * kv
                l_valid = cu_k_e_max - l_block_start
                for i in SERIAL(kv):
                    if 0:
                        logits_l[0, i] = 0
                SET_FLAG('V', 'MTE3', SIG_LOGITS_L)
                WAIT_FLAG('V', 'MTE3', SIG_LOGITS_L)
                SET_FLAG('MTE3', 'V', SIG_LOGITS_L)
            WAIT_FLAG('V', 'MTE2', SIG_S_E)
            WAIT_FLAG('V', 'MTE2', SIG_S_L)
            WAIT_FLAG('V', 'MTE2', SIG_W_UB)
            WAIT_FLAG('MTE3', 'V', SIG_LOGITS_E)
            WAIT_FLAG('MTE3', 'V', SIG_LOGITS_L)
    kernel(DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY)  # auto-invoke to trigger flag recording
def ref_paged_block_sparse_mqa_attn(q, kv_cache, topk_block_indices, kv_block_size, weights, context_lens, block_tables):
    (batch, seq_len, heads, index_dim) = q.shape
    topk = topk_block_indices.shape[2]
    q = q.float()
    kv_cache = kv_cache.float()
    weights = weights.float()
    for b in range(batch):
        ctx_len = context_lens[b].item()
        for s in range(seq_len):
            for k_i in range(topk):
                logical_block = topk_block_indices[b, s, k_i].item()
                phys_block = block_tables[b, logical_block].item()
                k_block = kv_cache[phys_block, :, 0, :]
                scores = q[b, s, :, :] @ k_block.T
                scores = scores.relu()
                scores = scores * weights[b, s, :].unsqueeze(1)
                logits_val = scores.sum(dim=0)
                block_start = logical_block * kv_block_size
                pos_out = pos >= ctx_len
                logits_val[pos_out] = float('-inf')
                logits_out[b, s, k_i, :] = logits_val
def test_paged_block_sparse_mqa_attn(batch, seq_len, num_phys_blocks, heads, index_dim, kv_block_size, topk, max_blocks, dtype):
    kernel = paged_block_sparse_mqa_attn_return_logits(batch=batch, seq_len=seq_len, num_phys_blocks=num_phys_blocks, kv_block_size=kv_block_size, topk=topk, heads=heads, index_dim=index_dim, max_blocks=max_blocks)
    pass  # stripped: print(kernel.get_kernel_source())
    device = 'npu'
    total_tokens = batch * seq_len
    topk_groups = topk // 4
    q = q_cpu.to(device)
    kv_cache = kv_cache_cpu.to(device)
    weights = weights_cpu.to(device)
    context_lens = context_lens_cpu.to(device)
    block_tables = block_tables_cpu.to(device)
    topk_block_indices = topk_block_indices_cpu.to(device)
    q_flat = q.reshape(total_tokens, heads, index_dim).contiguous()
    topk_flat = topk_block_indices.reshape(total_tokens, topk).contiguous()
    weights_flat = weights.reshape(total_tokens, heads).contiguous()
    pass  # stripped: torch.npu.synchronize()
    logits = kernel(q_flat, kv_cache, topk_flat, weights_flat, context_lens, block_tables)
    pass  # stripped: torch.npu.synchronize()
    ref_logits = ref_paged_block_sparse_mqa_attn(q, kv_cache, topk_block_indices, kv_block_size, weights, context_lens, block_tables)
    pass  # stripped: torch.npu.synchronize()
    logits_flat = logits.view(batch, seq_len, topk * kv_block_size)
    pass  # stripped: torch.testing.assert_close(ref_logits, logits_flat, rtol=0.0
    pass  # stripped: print(f'Test passed! batch={batch}, seq_len={seq_len}, heads
    pass  # stripped: print(f'  grid: [{batch}, {topk_groups}]  Q: {q.shape}  Logi


paged_block_sparse_mqa_attn_return_logits(1, 1, 1, 1, 4, 1, 1, 1, 1, 1)
