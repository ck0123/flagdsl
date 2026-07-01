from flagdsl.builtins import *

def main():
    block_M, block_N, block_K = 128, 256, 64
    VEC_NUM = 2
    m_num, n_num = 1024 // block_M, 1024 // block_N

    cid, vid = 0, 0

    with SCOPE("C"):
        loop_k = CEILDIV(1024, block_K)
        for k in SERIAL(loop_k):
            pass  # T.copy(A[...], A_L1)
            pass  # T.copy(B[...], B_L1)

            BARRIER_ALL()
            if k == 0:
                pass  # T.gemm_v0(A_L1, B_L1, C_L0, init=True)
            else:
                pass  # T.gemm_v0(A_L1, B_L1, C_L0)

            BARRIER_ALL()

        pass  # T.copy(C_L0, C[...])

        SET_CROSS_FLAG("FIX", 0)

    with SCOPE("V"):
        WAIT_CROSS_FLAG(0)

        pass  # T.copy(C[...], c_ub)
        pass  # T.copy(D[...], d_ub)

        BARRIER_ALL()
        pass  # T.tile.add(c_ub, c_ub, d_ub)
        BARRIER_ALL()

        pass  # T.copy(c_ub, C[...])
