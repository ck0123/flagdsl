# flagDSL rewrite of linear_attention_and_rnn/gdn/gdn_chunk_o.py
# C: 2 set_cross_flag (0, 2) + 1 wait_cross_flag (1)
# V: 2 wait_cross_flag (0, 2) + 1 set_cross_flag (1)
from v2.runtime.builtins import *

bk_num = 4
bv_num = 2

with SCOPE("C"):
    for i in SERIAL(bk_num):
        pass
    SET_CROSS_FLAG("FIX", 0)
    WAIT_CROSS_FLAG(1)
    for i in SERIAL(bv_num):
        pass
    SET_CROSS_FLAG("FIX", 2)

with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
    SET_CROSS_FLAG("MTE3", 1)
    WAIT_CROSS_FLAG(2)
