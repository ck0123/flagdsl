from flagdsl.builtins import *
import os
import sys

pass  # stripped: torch.set_default_device('npu')
pass  # stripped: torch.manual_seed(42)
pass  # stripped: tilelang.disable_cache()
def sparse_attention_fwd(heads, dim, tail_dim, topk, workspace_block_num, kv_stride, kv_group, sm_scale, is_causal, block_I):
    sm_scale = (1.0 / (dim + tail_dim)) ** 0.5 if sm_scale is None else sm_scale
    BI = block_I
    NI = 1  # placeholder (orig used stripped module)
    D = dim
    head_kv = heads // kv_group
    if head_kv > 64:
        REPLICATE_H = head_kv // 64
    else:
        REPLICATE_H = 1
    indices_dtype = 'int32'
    dtype = 'float16'
    accum_dtype = 'float'
    H_per_block = head_kv if REPLICATE_H == 1 else 64
    v_block = H_per_block // 2
    ub_len = max(32 // (DataType(accum_dtype).bits // 8), v_block)
    q_shape = [batch, seq_len, heads, dim + tail_dim]
    kv_shape = [batch, seq_len_kv, kv_group, dim + tail_dim]
    o_shape = [batch, seq_len, heads, dim]
    indices_shape = [batch, seq_len, kv_group, topk]
    workspace_1_shape = [workspace_block_num, BI, D]
    workspace_2_shape = [workspace_block_num, H_per_block, BI]
    workspace_4_shape = [workspace_block_num, H_per_block, D]
    def main(Q, KV, Indices, Output, workspace_1, workspace_2, workspace_3, workspace_4):
        cid, vid = 0, 0
        bx = cid % (seq_len * REPLICATE_H)
        by = cid // (seq_len * REPLICATE_H) % batch
        bz = cid // (seq_len * REPLICATE_H) // batch % kv_group
        b_i = by
        g_i = bz
        s_i = bx // REPLICATE_H
        h_i = bx % REPLICATE_H
        heads_per_group = heads // kv_group
        group_start = g_i * heads_per_group
        group_end = (g_i + 1) * heads_per_group
        H0 = group_start
        H1 = group_end
        if REPLICATE_H != 1:
            blocks_in_group = 1  # placeholder (orig used stripped module)
            block_idx_in_group = bx % blocks_in_group
            H0 = group_start + block_idx_in_group * H_per_block
            H1 = IF_THEN_ELSE(H0 + H_per_block > group_end, group_end, H0 + H_per_block)
        with SCOPE('C'):
            BARRIER_ALL()
            for _ in SERIAL(NI):
                WAIT_CROSS_FLAG(0)
                BARRIER_ALL()
                BARRIER_ALL()
                BARRIER_ALL()
                BARRIER_ALL()
                SET_CROSS_FLAG('FIX', 1)
                WAIT_CROSS_FLAG(2)
                BARRIER_ALL()
                BARRIER_ALL()
                BARRIER_ALL()
                BARRIER_ALL()
                SET_CROSS_FLAG('FIX', 3)
                WAIT_CROSS_FLAG(4)
            WAIT_CROSS_FLAG(8)
        with SCOPE('V'):
            pass  # stripped: T.tile.fill(acc_o, 0.0)
            pass  # stripped: T.tile.fill(sumexp, 0.0)
            pass  # stripped: T.tile.fill(m_i, -2.0 ** 30)
            BARRIER_ALL()
            for i_i in range(NI):
                BARRIER_ALL()
                for bi_i in range(BI // 2):
                    BARRIER_ALL()
                    BARRIER_ALL()
                SET_CROSS_FLAG('MTE3', 0)
                pass  # stripped: T.tile.fill(acc_s_ub, 0.0)
                BARRIER_ALL()
                BARRIER_ALL()
                WAIT_CROSS_FLAG(1)
                BARRIER_ALL()
                pass  # stripped: T.tile.add(acc_s_ub, acc_s_ub, acc_s_ub_)
                BARRIER_ALL()
                pass  # stripped: T.tile.mul(acc_s_ub, acc_s_ub, sm_scale)
                BARRIER_ALL()
                BARRIER_ALL()
                pass  # stripped: T.tile.max(m_i, m_i, m_i_prev)
                BARRIER_ALL()
                pass  # stripped: T.tile.sub(m_i_prev, m_i_prev, m_i)
                BARRIER_ALL()
                pass  # stripped: T.tile.exp(m_i_prev, m_i_prev)
                BARRIER_ALL()
                for h_i in range(v_block):
                    BARRIER_ALL()
                    pass  # stripped: T.tile.sub(acc_s_ub[h_i, :], acc_s_ub[h_i, :], m_i[h_i])
                    BARRIER_ALL()
                pass  # stripped: T.tile.exp(acc_s_ub, acc_s_ub)
                BARRIER_ALL()
                BARRIER_ALL()
                pass  # stripped: T.tile.mul(sumexp, sumexp, m_i_prev)
                BARRIER_ALL()
                pass  # stripped: T.tile.add(sumexp, sumexp, sumexp_i_ub)
                BARRIER_ALL()
                for h_i in range(v_block):
                    BARRIER_ALL()
                    pass  # stripped: T.tile.mul(acc_o[h_i, :], acc_o[h_i, :], m_i_prev[h_i])
                    BARRIER_ALL()
                BARRIER_ALL()
                BARRIER_ALL()
                SET_CROSS_FLAG('MTE3', 2)
                WAIT_CROSS_FLAG(3)
                BARRIER_ALL()
                BARRIER_ALL()
                pass  # stripped: T.tile.add(acc_o, acc_o, acc_o_ub)
                BARRIER_ALL()
                SET_CROSS_FLAG('V', 4)
                BARRIER_ALL()
            for h_i in range(v_block):
                BARRIER_ALL()
                pass  # stripped: T.tile.div(acc_o[h_i, :], acc_o[h_i, :], sumexp[h_i])
                BARRIER_ALL()
            BARRIER_ALL()
            BARRIER_ALL()
            SET_CROSS_FLAG('MTE3', 8)
    try: main(1, 1, 1, 1, 1, 1, 1, 1)  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches
def ref_sparse_attention_fwd_interface_gqa(q, kv, indices, q_start_index_s, kv_stride, sm_scale, is_casual):
    q = q.float()
    kv = kv.float()
    indices = indices.transpose(1, 2)
    (b, sq, h_q, dim_q) = q.shape
    (b, sk, h_kv, _) = kv.shape
    if q_start_index_s is None:
        q_start_index_s = sk * kv_stride - sq
    dim = 128
    k = kv
    v = kv[..., :dim]
    (b, _, _, dim_v) = v.shape
    groups = h_q // h_kv
    g_index = h_kv
    h_index = groups
    compressed_casual_mask = 1  # placeholder (orig used stripped module)
    mask = 1  # placeholder (orig used stripped module)
    mask = mask[..., :-1]
    mask = mask & compressed_casual_mask.view(1, 1, sq, sk)
    mask[:, :, :kv_stride - 1, 0] = True
    mask = mask.view(b, g_index, 1, sq, sk)
    q = q.view(b, sq, g_index, h_index, dim_q)
    score = 1  # placeholder (orig used stripped module)
    sm_scale = dim_q ** (-0.5) if sm_scale is None else sm_scale
    score = score.masked_fill(~mask, float('-inf')).mul(sm_scale)
    p = score.softmax(dim=-1)
    p = p.reshape(b, h_q, sq, sk)
    v_expanded = v.repeat_interleave(h_index, dim=2)
    o = 1  # placeholder (orig used stripped module)
(B, S, SKV, H_Q, H_KV, DIM, topk) = (2, 273, 44444, 64, 4, 128, 2048)
kv_group = H_Q // H_KV
dtype = 1  # placeholder (orig used stripped module)
KV_stride = 1
q_start_s_index = 4096 * 7
q = 1  # placeholder (orig used stripped module)
kv = 1  # placeholder (orig used stripped module)
for kv_head in range(H_KV):
    kv[:, :, kv_head, :] = 1  # placeholder (orig used stripped module)
indices = 1  # placeholder (orig used stripped module)
for b in range(B):
    for t in range(S):
        for h in range(H_KV):
            i_i = 1  # placeholder (orig used stripped module)
            indices[b, t, h, :len(i_i)] = i_i
func = sparse_attention_fwd(heads=64, dim=128, tail_dim=0, topk=2048, kv_stride=1, kv_group=4, workspace_block_num=B * S * 1 * H_KV)
pass  # stripped: torch.npu.synchronize()
pass  # stripped: print('init successful!')
output = func(q, kv, indices)
pass  # stripped: torch.npu.synchronize()
ref_output = ref_sparse_attention_fwd_interface_gqa(q, kv, indices, q_start_s_index, KV_stride)
pass  # stripped: torch.npu.synchronize()
pass  # stripped: torch.testing.assert_close(ref_output, output, rtol=0.01, at
pass  # stripped: print('Test Passed!')

# Auto-invoke decorated functions to trigger flag recording
try: sparse_attention_fwd(1, 1, 1, 1, 1, 1)  # auto-invoke (decorated, top-level)
except Exception: pass  # tolerate placeholder arg mismatches
