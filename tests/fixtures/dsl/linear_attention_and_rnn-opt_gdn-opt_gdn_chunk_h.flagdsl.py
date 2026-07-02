# flagDSL rewrite of linear_attention_and_rnn/opt_gdn/opt_gdn_chunk_h.py
# 28 flag ops, C+V. C has cross_flag ping-pong (0,1,2,3); V has set_flag chains.
from v2.runtime.builtins import *

chunk_num = 2

with SCOPE("C"):
    for i in SERIAL(chunk_num):
        SET_CROSS_FLAG("FIX", 0)
        WAIT_CROSS_FLAG(1)
        SET_CROSS_FLAG("FIX", 2)
        WAIT_CROSS_FLAG(3)

with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("v", "s", 0)
    WAIT_FLAG("v", "s", 0)
    for i in SERIAL(chunk_num):
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        WAIT_CROSS_FLAG(0)
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        SET_FLAG("v", "mte3", 0)
        WAIT_FLAG("v", "mte3", 0)
        SET_CROSS_FLAG("MTE3", 1)
        SET_FLAG("mte3", "s", 0)
        WAIT_FLAG("mte3", "s", 0)
        SET_FLAG("v", "mte2", 0)
        WAIT_FLAG("v", "mte2", 0)
        WAIT_CROSS_FLAG(2)
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        for j in SERIAL(2):
            SET_FLAG("v", "mte3", 0)
            WAIT_FLAG("v", "mte3", 0)
        # orig has additional set_flag("v","mte3",0) at line 163 after the inner loop
        SET_FLAG("v", "mte3", 0)
        WAIT_FLAG("v", "mte3", 0)
        SET_CROSS_FLAG("MTE3", 3)
