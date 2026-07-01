# flagDSL rewrite of linear_attention_and_rnn/opt_gdn/opt_gdn_chunk_o.py
# 20 flag ops, C+V scope. C has outer-set pattern (set_cross_flag 0/2 outside loops).
# Wait_cross_flag(1) is in C scope (line 79); set_cross_flag("MTE3",1) is in V scope (line 120).
from flagdsl.builtins import *

bk_num = 2
bv_num = 2

with SCOPE("C"):
    for i in SERIAL(bk_num):
        pass
    for i in SERIAL(bk_num):
        pass
    SET_CROSS_FLAG("FIX", 0)
    WAIT_CROSS_FLAG(1)
    for i in SERIAL(bv_num):
        pass
    SET_CROSS_FLAG("FIX", 2)

with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_CROSS_FLAG("MTE3", 1)
    for i in SERIAL(bv_num):
        WAIT_CROSS_FLAG(0)
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        SET_FLAG("v", "mte2", 0)
        WAIT_FLAG("v", "mte2", 0)
        SET_FLAG("v", "mte3", 0)
        WAIT_FLAG("v", "mte3", 0)
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        WAIT_CROSS_FLAG(2)
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        SET_FLAG("v", "mte3", 0)
        WAIT_FLAG("v", "mte3", 0)
