from flagdsl.builtins import *
import os
import sys

pass  # stripped: tilelang.cache.clear_cache()
def matmul(M, N, K, block_M, block_N, block_K, K_L1, S1, S2, dtype, accum_dtype):
    core_num = 20
    def init_flag():
        SET_FLAG('mte1', 'mte2', 0)
        SET_FLAG('mte1', 'mte2', 1)
        SET_FLAG('m', 'mte1', 0)
        SET_FLAG('m', 'mte1', 1)
        SET_FLAG('fix', 'm', 0)
    def clear_flag():
        WAIT_FLAG('mte1', 'mte2', 0)
        WAIT_FLAG('mte1', 'mte2', 1)
        WAIT_FLAG('m', 'mte1', 0)
        WAIT_FLAG('m', 'mte1', 1)
        WAIT_FLAG('fix', 'm', 0)
    def main(A, B, C):
        cid, vid = 0, 0
        with SCOPE('C'):
            pass  # stripped: init_flag()
            for (bx, by) in 0:
                loop_k = CEILDIV(K, K_L1)
                WAIT_FLAG('mte1', 'mte2', 0)
                SET_FLAG('mte2', 'mte1', 0)
                WAIT_FLAG('fix', 'm', 0)
                for k in SERIAL(loop_k):
                    if k < loop_k - 1:
                        WAIT_FLAG('mte1', 'mte2', (k + 1) % S1)
                        SET_FLAG('mte2', 'mte1', (k + 1) % S1)
                    loop_kk = CEILDIV(K_L1, block_K)
                    for kk in SERIAL(loop_kk):
                        if kk == 0:
                            WAIT_FLAG('mte2', 'mte1', k % S1)
                        WAIT_FLAG('m', 'mte1', kk % S2)
                        if kk == 3:
                            SET_FLAG('mte1', 'mte2', k % S1)
                        SET_FLAG('mte1', 'm', kk % S2)
                        WAIT_FLAG('mte1', 'm', kk % S2)
                        SET_FLAG('m', 'mte1', kk % S2)
                SET_FLAG('m', 'fix', 0)
                WAIT_FLAG('m', 'fix', 0)
                SET_FLAG('fix', 'm', 0)
            pass  # stripped: clear_flag()
    try: init_flag()  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches
    try: clear_flag()  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches
    try: main(1, 1, 1)  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches

# Auto-invoke decorated functions to trigger flag recording
try: matmul(1, 1, 1, 1, 1, 1, 1, 1, 1)  # auto-invoke (decorated, top-level)
except Exception: pass  # tolerate placeholder arg mismatches
