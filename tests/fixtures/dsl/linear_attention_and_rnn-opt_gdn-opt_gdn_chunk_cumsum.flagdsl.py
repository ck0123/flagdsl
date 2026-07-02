# flagDSL rewrite of linear_attention_and_rnn/opt_gdn/opt_gdn_chunk_cumsum.py
# 6 flag ops, single V scope.
from v2.runtime.builtins import *

with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    for i in SERIAL(2):
        SET_FLAG("v", "s", 0)
        WAIT_FLAG("v", "s", 0)
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)
