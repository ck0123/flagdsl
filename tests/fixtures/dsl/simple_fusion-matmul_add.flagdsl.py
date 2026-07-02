# flagDSL rewrite of simple_fusion/matmul_add.py
# Original: tilelang-ascend/examples/simple_fusion/matmul_add.py
# All T.copy / T.gemm_v0 / T.tile.add stripped to pass.
# T.alloc_* / T.annotate_address removed (R8/R10 read orig via address_reader).
from v2.runtime.builtins import *

M = N = K = 1024
block_M, block_N, block_K = 128, 256, 64

m_num = M // block_M
n_num = N // block_N

cid, vid = 0, 0

with SCOPE("C"):
    loop_k = CEILDIV(K, block_K)
    for k in SERIAL(loop_k):
        BARRIER_ALL()
        BARRIER_ALL()
    SET_CROSS_FLAG("FIX", 0)

with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
    BARRIER_ALL()
    BARRIER_ALL()
