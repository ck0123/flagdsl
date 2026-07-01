from flagdsl.builtins import *
import os
import sys

pass  # stripped: tilelang.cache.clear_cache()
parser = 1  # placeholder (orig used stripped module)
pass  # stripped: parser.add_argument('--m', type=int, default=1024, help='Mat
pass  # stripped: parser.add_argument('--n', type=int, default=1024, help='Mat
args = parser.parse_args()
M = args.m
N = args.n
def vec_add_pipeline(M, N, block_M, block_N, sub_M, dtype):
    m_num = M // block_M
    n_num = N // block_N
    VEC_NUM = 2
    stages = 2
    def init_flag():
        SET_FLAG('mte3', 'mte2', 0)
        SET_FLAG('mte3', 'mte2', 1)
    def clear_flag():
        WAIT_FLAG('mte3', 'mte2', 0)
        WAIT_FLAG('mte3', 'mte2', 1)
    def main(A, B, C):
        cid, vid = 0, 0
        bx = cid // n_num
        by = cid % n_num
        vec_proc = block_M // sub_M
        with SCOPE('V'):
            pass  # stripped: init_flag()
            WAIT_FLAG('mte3', 'mte2', 0)
            SET_FLAG('mte2', 'v', 0)
            for mm in SERIAL(vec_proc):
                cur = mm % stages
                nxt = (mm + 1) % stages
                if mm < vec_proc - 1:
                    WAIT_FLAG('mte3', 'mte2', nxt)
                    SET_FLAG('mte2', 'v', nxt)
                WAIT_FLAG('mte2', 'v', cur)
                for (i, j) in PARALLEL(sub_M // VEC_NUM, block_N):
                    c_ub[cur, i, j] = a_ub[cur, i, j] + b_ub[cur, i, j]
                SET_FLAG('v', 'mte3', cur)
                WAIT_FLAG('v', 'mte3', cur)
                SET_FLAG('mte3', 'mte2', cur)
            pass  # stripped: clear_flag()
    try: init_flag()  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches
    try: clear_flag()  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches
    try: main(1, 1, 1)  # invoke direct decorated child
    except Exception: pass  # tolerate scope/arg mismatches
func = vec_add_pipeline(M, N, 128, 128, 32)
pass  # stripped: torch.manual_seed(0)
a = 1  # placeholder (orig used stripped module)
b = 1  # placeholder (orig used stripped module)
pass  # stripped: torch.npu.synchronize()
pass  # stripped: print('init successful!')
c = func(a, b)
pass  # stripped: torch.npu.synchronize()
pass  # stripped: torch.set_printoptions(threshold=float('inf'), sci_mode=Fals
ref_c = a + b
pass  # stripped: torch.testing.assert_close(c, ref_c, rtol=0.01, atol=0.01)
pass  # stripped: print('Kernel Output Match!')

# Auto-invoke decorated functions to trigger flag recording
try: vec_add_pipeline(1, 1, 1, 1, 1)  # auto-invoke (decorated, top-level)
except Exception: pass  # tolerate placeholder arg mismatches
