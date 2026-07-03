from v2.runtime.builtins import *
import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
pass  # stripped: sys.path.append(parent_dir)
def init_test():
    pass  # stripped: torch.set_default_device('npu')
    pass  # stripped: torch.manual_seed(42)
    pass  # stripped: tilelang.disable_cache()
pass_configs = 0  # placeholder (orig used stripped module)
def sparse_attention_fwd(q_heads, dim, rope_dim, topk, kv_heads, scale, is_causal, n_base_size, m_base_size, dtype, block_size, core_num):
    scale = (1.0 / (dim + rope_dim)) ** 0.5 if scale is None else scale
    g = q_heads // kv_heads
    q_shape = [batch, seq_len, q_heads, dim + rope_dim]
    o_shape = [batch, seq_len, q_heads, dim]
    indices_shape = [seq_len, kv_heads, topk]
    kv_shape = [block_num, block_size, 1, dim + rope_dim]
    indices_dtype = 'int32'
    accum_dtype = 'float'
    n_block_num = CEILDIV(topk, n_base_size)
    if g > m_base_size:
        g_block_num = g // m_base_size
    else:
        g_block_num = 1
    kernel_count = batch * seq_len * g_block_num * kv_heads
    m_base_size_v = m_base_size // 2
    n_base_size_v = n_base_size // 2
    vec0_copy_out_size = 32
    k_l0_size = 64
    mm2_k_l0_size = 32
    def main_pipelined(Q, KV, Indices, Output, actual_q_len, actual_kv_len, block_table, workspace_1, workspace_2, workspace_3, workspace_4, workspace_5):
        cid, vid = 0, 0
        single_core_load = CEILDIV(kernel_count, core_num)
        used_core_num = CEILDIV(kernel_count, single_core_load)
        tail_block_size = kernel_count - (used_core_num - 1) * single_core_load
        start_idx = cid * single_core_load
        end_idx = IF_THEN_ELSE(cid == used_core_num - 1, start_idx + tail_block_size, start_idx + single_core_load)
        if cid < used_core_num:
            for block_idx in SERIAL(start_idx, end_idx):
                bx = block_idx % (g_block_num * seq_len)
                by = block_idx // (g_block_num * seq_len) % batch
                bz = block_idx // (g_block_num * seq_len) // batch % kv_heads
                b_i = by
                g_i = bz
                s1g_i = bx
                s_i = s1g_i // g_block_num
                H0 = g_i * g + (0 if g_block_num == 1 else s1g_i % g_block_num * m_base_size)
                H1 = H0 + m_base_size
                act_q_len = actual_q_len[b_i]
                actual_len = actual_kv_len[b_i]
                if s_i < act_q_len:
                    pass  # stripped: T.tile.fill(acc_o_ub, 0.0)
                    pass  # stripped: T.tile.fill(log_sum, 0.0)
                    pass  # stripped: T.tile.fill(score_max, 2.0 ** 30)
                    for i_i in SERIAL(n_block_num):
                        SET_FLAG('mte2', 'v', 5)
                        WAIT_FLAG('mte2', 'v', 5)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.compare(mask_ub, indices_ub_float, T.float32(actual_l
                        for bi_i in range(n_base_size_v):
                            idx = bi_i % vec0_copy_out_size
                            g_copy_out_time = 0  # placeholder (orig used T.<strip>)
                            task_id = g_copy_out_time % 2
                            if g_copy_out_time > 1 and bi_i % vec0_copy_out_size == 0:
                                WAIT_FLAG('mte3', 'mte2', task_id)
                            index_i = indices_ub_[bi_i + vid * n_base_size_v]
                            block_idx = index_i // block_size
                            block_i = block_table[b_i, block_idx]
                            block_inter = index_i % block_size
                            if (bi_i + 1) % vec0_copy_out_size == 0:
                                SET_FLAG('mte2', 'mte3', task_id)
                                WAIT_FLAG('mte2', 'mte3', task_id)
                                if 0:
                                    SET_FLAG('mte3', 'mte2', task_id)
                        loop_kk = CEILDIV(dim + rope_dim, k_l0_size)
                        SET_FLAG('mte2', 'mte1', 1)
                        WAIT_FLAG('mte2', 'mte1', 1)
                        for kk in range(loop_kk):
                            task_id = kk % 2
                            if kk > 1:
                                WAIT_FLAG('m', 'mte1', task_id)
                            if kk < loop_kk - 1:
                                pass
                            else:
                                pass
                            SET_FLAG('mte1', 'm', task_id)
                            WAIT_FLAG('mte1', 'm', task_id)
                            PIPE_BARRIER('m')
                            if kk < loop_kk - 2:
                                SET_FLAG('m', 'mte1', task_id)
                        SET_FLAG('m', 'fix', 2)
                        WAIT_FLAG('m', 'fix', 2)
                        SET_FLAG('mte2', 'v', 0)
                        WAIT_FLAG('mte2', 'v', 0)
                        for i in SERIAL(m_base_size_v):
                            pass  # stripped: T.tile.select(acc_s_ub[i, :], mask_ub, acc_s_ub[i, :], -T.in
                        PIPE_BARRIER('v')
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.mul(score_max, score_max, -scale)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.min(score_max, score_max, score_max_pre)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.broadcast(score_max_broadcast, score_max)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.axpy(score_max_broadcast, acc_s_ub, scale)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.exp(acc_s_ub, score_max_broadcast)
                        PIPE_BARRIER('v')
                        PIPE_BARRIER('v')
                        SET_FLAG('v', 'mte3', 1)
                        WAIT_FLAG('v', 'mte3', 1)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.sub(score_max_pre, score_max, score_max_pre)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.exp(score_max_pre, score_max_pre)
                        PIPE_BARRIER('v')
                        loop_kk = CEILDIV(n_base_size, mm2_k_l0_size)
                        SET_FLAG('mte2', 'mte1', 3)
                        WAIT_FLAG('mte2', 'mte1', 3)
                        for kk in range(loop_kk):
                            task_id = kk % 2 + 2
                            if kk > 1:
                                WAIT_FLAG('m', 'mte1', task_id)
                            SET_FLAG('mte1', 'm', task_id)
                            WAIT_FLAG('mte1', 'm', task_id)
                            PIPE_BARRIER('m')
                            if kk < loop_kk - 2:
                                SET_FLAG('m', 'mte1', task_id)
                        SET_FLAG('m', 'fix', 4)
                        WAIT_FLAG('m', 'fix', 4)
                        pass  # stripped: T.tile.mul(log_sum, log_sum, score_max_pre)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.add(log_sum, log_sum, score_sum)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.broadcast(score_scale_broadcast, score_max_pre)
                        PIPE_BARRIER('v')
                        pass  # stripped: T.tile.mul(acc_o_ub, acc_o_ub, score_scale_broadcast)
                        PIPE_BARRIER('v')
                        SET_FLAG('mte2', 'v', 2)
                        WAIT_FLAG('mte2', 'v', 2)
                        pass  # stripped: T.tile.add(acc_o_ub, acc_o_ub, acc_o_ub_temp)
                        PIPE_BARRIER('v')
                    pass  # stripped: T.tile.broadcast(log_sum_broadcast, log_sum)
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.div(acc_o_ub, acc_o_ub, log_sum_broadcast)
                    PIPE_BARRIER('v')
                    SET_FLAG('v', 'mte3', 9)
                    WAIT_FLAG('v', 'mte3', 9)
    main_pipelined(DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY)  # auto-invoke to trigger flag recording
core_num = 24
block_num = 20
block_size = 128
def sparse_attn_tilelang(query, key, value, sparse_indices, scale_value, sparse_block_size, actual_seq_lengths_query, actual_seq_lengths_kv, query_rope, key_rope, layout_query, layout_kv, sparse_mode, block_table, attention_mode):
    query = query.unsqueeze(0)
    query_rope = query_rope.unsqueeze(0)
    pass  # stripped: print(query.shape)
    (block_num, block_size, num_head_kv, dim) = key.size()
    pass  # stripped: print('query_rope.shape=', query_rope.shape)
    pass  # stripped: print('key_rope.shape=', key_rope.shape)
    query = 0  # placeholder (orig used stripped module)
    key_value = 0  # placeholder (orig used stripped module)
    pass  # stripped: print('q.shape=', query.shape)
    pass  # stripped: print('kv.shape=', key_value.shape)
    pass  # stripped: print('indices=', sparse_indices.shape)
    pass  # stripped: print('actual_q_len=', actual_seq_lengths_query)
    pass  # stripped: print('actual_kv_len=', actual_seq_lengths_kv)
    pass  # stripped: print('block_table=', block_table.shape)
    kernel = sparse_attention_fwd(q_heads=128, dim=512, rope_dim=64, topk=2048, scale=scale_value, core_num=24, block_size=block_size)
    output = kernel(query, key_value, sparse_indices, actual_seq_lengths_query, actual_seq_lengths_kv, block_table)
    output = output.squeeze(0)
    pass  # stripped: print(type(output))


batch = 1
seq_len = 1
block_num = 1
block_size = 1
sparse_attention_fwd(2, 2, 0, 1, 1, None, True, 1, 2, 'float16', block_size, 1)
