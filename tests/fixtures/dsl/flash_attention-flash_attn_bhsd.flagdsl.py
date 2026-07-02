from v2.runtime.builtins import *

# Config derived from original (B,S,H,D = 1,128,1,512) and kernel params.
batch, seq_len, heads, dim = 1, 128, 1, 512
block_M, block_N = 64, 64
num_iters = CEILDIV(seq_len, block_N)


def main():
    cid, vid = 0, 0

    with SCOPE("C"):
        pass  # stripped: T.copy(Q[bz, by, bx*block_M:(bx+1)*block_M, :], q_l1)
        BARRIER_ALL()
        for k in SERIAL(num_iters):
            pass  # stripped: T.copy(K[bz, by, k*block_N:(k+1)*block_N, :], k_l1)
            BARRIER_ALL()

            pass  # stripped: T.gemm_v0(q_l1, k_l1, acc_s_l0c, transpose_B=True, init=True)
            BARRIER_ALL()

            pass  # stripped: T.copy(acc_s_l0c, workspace_1[cid, :, :])
            BARRIER_ALL()
            SET_CROSS_FLAG("FIX", 0)

            WAIT_CROSS_FLAG(1)
            BARRIER_ALL()

            pass  # stripped: T.copy(workspace_2[cid, :, :], acc_s_l1)
            pass  # stripped: T.copy(V[bz, by, k*block_N:(k+1)*block_N, :], v_l1)
            BARRIER_ALL()

            pass  # stripped: T.gemm_v0(acc_s_l1, v_l1, acc_o_l0c, init=True)
            BARRIER_ALL()

            pass  # stripped: T.copy(acc_o_l0c, workspace_3[cid, :, :])
            BARRIER_ALL()

            SET_CROSS_FLAG("FIX", 2)
            WAIT_CROSS_FLAG(3)

    with SCOPE("V"):

        pass  # stripped: T.tile.fill(acc_o, 0.0)
        pass  # stripped: T.tile.fill(sumexp, 0.0)
        pass  # stripped: T.tile.fill(m_i, -2**30)
        BARRIER_ALL()

        for _k in SERIAL(num_iters):
            pass  # stripped: T.tile.fill(acc_s_ub, 0.0)
            BARRIER_ALL()

            pass  # stripped: T.copy(m_i, m_i_prev)
            BARRIER_ALL()

            WAIT_CROSS_FLAG(0)
            pass  # stripped: T.copy(workspace_1[cid, vid*block_M//2:..., :], acc_s_ub_)
            BARRIER_ALL()

            pass  # stripped: T.tile.add(acc_s_ub, acc_s_ub, acc_s_ub_)
            BARRIER_ALL()

            pass  # stripped: T.tile.mul(acc_s_ub, acc_s_ub, sm_scale)
            BARRIER_ALL()

            pass  # stripped: T.reduce_max(acc_s_ub, m_i, dim=-1)
            BARRIER_ALL()

            pass  # stripped: T.tile.max(m_i, m_i, m_i_prev)
            BARRIER_ALL()

            pass  # stripped: T.tile.sub(m_i_prev, m_i_prev, m_i)
            BARRIER_ALL()

            pass  # stripped: T.tile.exp(m_i_prev, m_i_prev)
            BARRIER_ALL()

            for h_i in range(block_M // 2):
                BARRIER_ALL()
                pass  # stripped: T.tile.sub(acc_s_ub[h_i, :], acc_s_ub[h_i, :], m_i[h_i])
                BARRIER_ALL()

            pass  # stripped: T.tile.exp(acc_s_ub, acc_s_ub)
            BARRIER_ALL()

            pass  # stripped: T.reduce_sum(acc_s_ub, sumexp_i_ub, dim=-1)
            BARRIER_ALL()

            pass  # stripped: T.tile.mul(sumexp, sumexp, m_i_prev)
            BARRIER_ALL()

            pass  # stripped: T.tile.add(sumexp, sumexp, sumexp_i_ub)
            BARRIER_ALL()

            for h_i in range(block_M // 2):
                BARRIER_ALL()
                pass  # stripped: T.tile.mul(acc_o[h_i, :], acc_o[h_i, :], m_i_prev[h_i])
                BARRIER_ALL()

            pass  # stripped: T.copy(acc_s_ub, acc_s_half)
            BARRIER_ALL()

            pass  # stripped: T.copy(acc_s_half, workspace_2[cid, vid*block_M//2:..., :])
            BARRIER_ALL()

            SET_CROSS_FLAG("MTE3", 1)

            WAIT_CROSS_FLAG(2)
            BARRIER_ALL()

            pass  # stripped: T.copy(workspace_3[cid, vid*block_M//2:..., :], acc_o_ub)
            BARRIER_ALL()

            pass  # stripped: T.tile.add(acc_o, acc_o, acc_o_ub)
            BARRIER_ALL()

            SET_CROSS_FLAG("V", 3)
            BARRIER_ALL()

        for h_i in range(block_M // 2):
            BARRIER_ALL()
            pass  # stripped: T.tile.div(acc_o[h_i, :], acc_o[h_i, :], sumexp[h_i])
            BARRIER_ALL()

        pass  # stripped: T.copy(acc_o, acc_o_half)
        BARRIER_ALL()
        pass  # stripped: T.copy(acc_o_half, Output[bz, by, bx*block_M+vid*block_M//2:..., :])


main()  # auto-invoke to trigger flag recording
