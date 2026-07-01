from flagdsl.builtins import *
import os
import sys

pass  # stripped: tilelang.cache.clear_cache()
parser = 1  # placeholder (orig used stripped module)
pass  # stripped: parser.add_argument('--m', type=int, default=8192, help='Mat
pass  # stripped: parser.add_argument('--n', type=int, default=1024, help='Mat
pass  # stripped: parser.add_argument('--k', type=int, default=8192, help='Mat
args = parser.parse_args()
M = args.m
N = args.n
K = args.k
def matmul(M, N, K, block_M, block_N, block_K, K_L1, S1, S2, dtype, accum_dtype):
    m_num = M // block_M
    n_num = N // block_N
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
            for i in SERIAL(CEILDIV(m_num * n_num, core_num)):
                cid = 0
                if cid < m_num * n_num:
                    bx = cid // n_num
                    by = cid % n_num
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
func = matmul(M, N, K, 128, 256, 64, 256, 2, 2)
pass  # stripped: print(func.get_kernel_source())
pass  # stripped: torch.manual_seed(0)
a = 1  # placeholder (orig used stripped module)
b = 1  # placeholder (orig used stripped module)
pass  # stripped: print('init successful!')
c = func(a, b)
ref_c = a @ b
pass  # stripped: torch.npu.synchronize()
pass  # stripped: print(c, ref_c)
tilelang_time = do_bench(lambda: func(a, b))
torch_time = do_bench(lambda: a @ b)
pass  # stripped: print(f'tilelang time: {tilelang_time} ms')
pass  # stripped: print(f'torch time: {torch_time} ms')
pass  # stripped: torch.testing.assert_close(c, ref_c, rtol=0.01, atol=0.01)
pass  # stripped: print('Kernel Output Match!')

# Auto-invoke decorated functions to trigger flag recording
try: matmul(1, 1, 1, 1, 1, 1, 1, 1, 1)  # auto-invoke (decorated, top-level)
except Exception: pass  # tolerate placeholder arg mismatches
