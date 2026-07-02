# flagDSL rewrite of sparse_flash_attention/example_sparse_flash_attn_gqa.py
# 12 cross_flag ops (6 set + 6 wait). Adds cross_flag 8 (init/teardown).
from v2.runtime.builtins import *

NI = 1
v_block = 1

with SCOPE("C"):
    for _ in SERIAL(NI):
        WAIT_CROSS_FLAG(0)
        SET_CROSS_FLAG("FIX", 1)
        WAIT_CROSS_FLAG(2)
        SET_CROSS_FLAG("FIX", 3)
        WAIT_CROSS_FLAG(4)
    WAIT_CROSS_FLAG(8)

with SCOPE("V"):
    SET_CROSS_FLAG("MTE3", 0)
    for i in SERIAL(v_block):
        pass
    WAIT_CROSS_FLAG(1)
    SET_CROSS_FLAG("MTE3", 2)
    WAIT_CROSS_FLAG(3)
    SET_CROSS_FLAG("V", 4)
    SET_CROSS_FLAG("MTE3", 8)
