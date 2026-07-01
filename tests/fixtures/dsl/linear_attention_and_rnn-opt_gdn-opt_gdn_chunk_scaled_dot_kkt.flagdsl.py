# flagDSL rewrite of linear_attention_and_rnn/opt_gdn/opt_gdn_chunk_scaled_dot_kkt.py
# 12 flag ops, C+V scope, V uses set_flag chains.
from flagdsl.builtins import *

bk_num = 2

with SCOPE("C"):
    for i in SERIAL(bk_num):
        pass
    SET_CROSS_FLAG("FIX", 0)

with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    for i in SERIAL(bk_num):
        SET_FLAG("v", "mte2", 0)
        WAIT_FLAG("v", "mte2", 0)
        SET_FLAG("v", "mte2", 0)
        WAIT_FLAG("v", "mte2", 0)
        WAIT_CROSS_FLAG(0)
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        SET_FLAG("v", "mte3", 0)
        WAIT_FLAG("v", "mte3", 0)
