from v2.runtime.builtins import *

VEC_NUM = 2
M = N = K = 1024
block_M, block_N, block_K = 64, 64, 64

m_num = M // block_M
n_num = N // block_N
k_num = CEILDIV(K, block_K)
block_M_2 = CEILDIV(block_M, VEC_NUM)

cid, vid = 0, 0

bm = cid // n_num
bn = cid % n_num

with SCOPE("C"):
    for bk in SERIAL(k_num):
        pass
    SET_CROSS_FLAG("FIX", 0)

with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
