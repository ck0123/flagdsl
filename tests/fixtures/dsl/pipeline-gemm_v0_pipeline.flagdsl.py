from v2.runtime.builtins import *

M = 8192
N = 1024
K = 8192
block_M, block_N, block_K = 128, 256, 64

m_num = M // block_M
n_num = N // block_N

cid, vid = 0, 0
bx = cid // n_num
by = cid % n_num

with SCOPE("C"):
    loop_k = CEILDIV(K, block_K)
    for k in PIPELINED(loop_k):
        BARRIER_ALL()
        pass
        pass
        if k == 0:
            pass
        else:
            pass
        BARRIER_ALL()
    pass
