from flagdsl.builtins import *
import os
import sys

pass  # stripped: torch.set_default_device('npu')
pass  # stripped: torch.manual_seed(0)
pass  # stripped: tilelang.disable_cache()
core_num = 24
def sparse_attention_fwd(heads, dim, tail_dim, topk, kv_stride, kv_group, sm_scale, is_causal, block_I, dtype):
    sm_scale = (1.0 / (dim + tail_dim)) ** 0.5 if sm_scale is None else sm_scale
    head_kv = heads // kv_group
    q_shape = [batch, seq_len, heads, dim + tail_dim]
    kv_shape = [batch, seq_len_kv, kv_group, dim + tail_dim]
    o_shape = [batch, seq_len, heads, dim]
    indices_shape = [batch, seq_len, kv_group, topk]
    indices_dtype = 'int32'
    accum_dtype = 'float'
    H = head_kv
    padded_H = 1  # placeholder (orig used stripped module)
    if padded_H != H:
        pass
    BI = block_I
    NI = 1  # placeholder (orig used stripped module)
    D = dim
    D_tail = tail_dim
    if head_kv > 64:
        REPLICATE_H = head_kv // 64
    else:
        REPLICATE_H = 1
    H_per_block = padded_H if REPLICATE_H == 1 else 64
    v_block = H_per_block // 2
    def main(Q, KV, Indices, Output, workspace_1, workspace_2, workspace_3, workspace_4, workspace_5):
        cid, vid = 0, 0
        for core_index in SERIAL(CEILDIV(seq_len * REPLICATE_H * batch * kv_group, core_num)):
            pid = core_index * core_num + cid
            if pid < seq_len * REPLICATE_H * batch * kv_group:
                bx = pid % (seq_len * REPLICATE_H)
                by = pid // (seq_len * REPLICATE_H) % batch
                bz = pid // (seq_len * REPLICATE_H) // batch % kv_group
                b_i = by
                g_i = bz
                s_i = bx // REPLICATE_H
                h_i = bx % REPLICATE_H
                H0 = g_i * padded_H + (0 if REPLICATE_H == 1 else bx % REPLICATE_H * 64)
                H1 = H0 + H_per_block
                with SCOPE('C'):
                    BARRIER_ALL()
                    for _ in SERIAL(NI):
                        WAIT_CROSS_FLAG(0)
                        BARRIER_ALL()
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
    try: main(1, 1, 1, 1, 1, 1, 1, 1, 1)  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches
func = sparse_attention_fwd(heads=128, dim=512, tail_dim=64, topk=2048, kv_stride=1)
def ref_sparse_attention_fwd_interface(q, kv, indices, q_start_index_s, kv_stride, sm_scale, is_casual):
    q = q.float()
    kv = kv.float()
    indices = indices.transpose(1, 2)
    (b, sq, h, dim_q) = q.shape
    (b, sk, g, _) = kv.shape
    if q_start_index_s is None:
        q_start_index_s = sk * kv_stride - sq
    dim = 512
    k = kv
    v = kv[..., :dim]
    (b, _, _, dim_v) = v.shape
    g_index = g
    h_index = h // g
    compressed_casual_mask = 1  # placeholder (orig used stripped module)
    mask = 1  # placeholder (orig used stripped module)
    mask = mask[..., :-1]
    mask = mask & compressed_casual_mask.view(1, 1, sq, sk)
    mask[:, :, :kv_stride - 1, 0] = True
    mask = mask.view(b, g_index, 1, sq, sk)
    q = q.view(b, sq, g, -1, dim_q)
    score = 1  # placeholder (orig used stripped module)
    sm_scale = dim_q ** (-0.5) if sm_scale is None else sm_scale
    score = score.masked_fill(~mask, float('-inf')).mul(sm_scale)
    p = score.softmax(dim=-1)
    p = p.view(b, g_index, h_index, -1, sq, sk)
    p = p.view(b, g, -1, sq, sk)
    o = 1  # placeholder (orig used stripped module)
    o = o.reshape(b, sq, h, dim_v)
(B, S, SKV, H, HKV, DQK, DV, topk) = (2, 273, 44444, 128, 1, 576, 512, 2048)
dtype = 1  # placeholder (orig used stripped module)
KV_stride = 1
q_start_s_index = 4096 * 7
q = 1  # placeholder (orig used stripped module)
kv = 1  # placeholder (orig used stripped module)
indices = 1  # placeholder (orig used stripped module)
for b in range(B):
    for t in range(S):
        for h in range(HKV):
            i_i = 1  # placeholder (orig used stripped module)
            indices[b, t, h, :len(i_i)] = i_i
pass  # stripped: torch.npu.synchronize()
pass  # stripped: print('init successful!')
output = func(q, kv, indices)
pass  # stripped: torch.npu.synchronize()
ref_output = ref_sparse_attention_fwd_interface(q, kv, indices, q_start_s_index, KV_stride)
pass  # stripped: torch.npu.synchronize()
pass  # stripped: print(f'obviously cmp ref and out, ref:{ref_output}, out:{ou
pass  # stripped: torch.testing.assert_close(ref_output, output, rtol=0.01, at
pass  # stripped: print('Test Passed!')

# Auto-invoke decorated functions to trigger flag recording
try: sparse_attention_fwd(1, 1, 1, 1, 1)  # auto-invoke (decorated, top-level)
except Exception: pass  # tolerate placeholder arg mismatches
