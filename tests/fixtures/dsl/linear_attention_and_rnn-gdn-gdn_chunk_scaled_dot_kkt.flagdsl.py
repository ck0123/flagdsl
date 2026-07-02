# flagDSL rewrite of linear_attention_and_rnn/gdn/gdn_chunk_scaled_dot_kkt.py
# C: set_cross_flag(0); V: wait_cross_flag(0).
from v2.runtime.builtins import *

bk_num = 4

with SCOPE("C"):
    for i in SERIAL(bk_num):
        pass
    SET_CROSS_FLAG("FIX", 0)

with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
