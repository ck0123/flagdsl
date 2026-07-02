# flagDSL rewrite of linear_attention_and_rnn/opt_gdn/opt_gdn_wy_fast.py
# 14 flag ops, V sets cross_flag, C waits.
from v2.runtime.builtins import *

with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)
    SET_CROSS_FLAG("MTE3", 2)
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)
    SET_CROSS_FLAG("MTE3", 1)

with SCOPE("C"):
    WAIT_CROSS_FLAG(2)
    WAIT_CROSS_FLAG(1)
