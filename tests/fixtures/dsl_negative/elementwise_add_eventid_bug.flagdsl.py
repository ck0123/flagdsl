from v2.runtime.builtins import *

M = N = 1024
block_M, block_N, sub_M = 128, 128, 32
VEC_NUM = 2
stages = 2

m_num = M // block_M
n_num = N // block_N

cid, vid = 0, 0
vec_proc = block_M // sub_M

# init_flag() macro inlined into V scope
with SCOPE("V"):
    SET_FLAG("mte3", "mte2", 0)
    SET_FLAG("mte3", "mte2", 1)
    WAIT_FLAG("mte3", "mte2", 0)
    pass  # stripped: T.copy(A[...], a_ub[0, :, :])
    pass  # stripped: T.copy(B[...], b_ub[0, :, :])
    SET_FLAG("mte2", "v", 99)  # BUG: event id mismatch (was 0)

    for mm in SERIAL(vec_proc):
        cur = mm % stages
        nxt = (mm + 1) % stages

        if mm < vec_proc - 1:
            WAIT_FLAG("mte3", "mte2", nxt)
            pass  # stripped: T.copy(A[...], a_ub[nxt, :, :])
            pass  # stripped: T.copy(B[...], b_ub[nxt, :, :])
            SET_FLAG("mte2", "v", nxt)

        WAIT_FLAG("mte2", "v", cur)
        pass  # stripped: elementwise add (T.Parallel)
        SET_FLAG("v", "mte3", cur)
        WAIT_FLAG("v", "mte3", cur)

        pass  # stripped: T.copy(c_ub[cur, :, :], C[...])
        SET_FLAG("mte3", "mte2", cur)

    # clear_flag() macro inlined
    WAIT_FLAG("mte3", "mte2", 0)
    WAIT_FLAG("mte3", "mte2", 1)
