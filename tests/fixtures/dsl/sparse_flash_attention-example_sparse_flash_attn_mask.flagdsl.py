# flagDSL rewrite of sparse_flash_attention/example_sparse_flash_attn_mask.py
# 10 cross_flag ops (5 set + 5 wait). Outer loop over core_index.
from v2.runtime.builtins import *

seq_len = 64
REPLICATE_H = 1
batch = 1
kv_group = 1
core_num = 1
NI = 1
v_block = 1

cid = 0

for core_index in SERIAL(CEILDIV(seq_len * REPLICATE_H * batch * kv_group, core_num)):
    pid = core_index * core_num + cid
    if pid < seq_len * REPLICATE_H * batch * kv_group:
        with SCOPE("C"):
            for _ in SERIAL(NI):
                WAIT_CROSS_FLAG(0)
                SET_CROSS_FLAG("FIX", 1)
                WAIT_CROSS_FLAG(2)
                SET_CROSS_FLAG("FIX", 3)
                WAIT_CROSS_FLAG(4)
        with SCOPE("V"):
            SET_CROSS_FLAG("MTE3", 0)
            for i in SERIAL(v_block):
                pass
            WAIT_CROSS_FLAG(1)
            SET_CROSS_FLAG("MTE3", 2)
            WAIT_CROSS_FLAG(3)
            SET_CROSS_FLAG("V", 4)
