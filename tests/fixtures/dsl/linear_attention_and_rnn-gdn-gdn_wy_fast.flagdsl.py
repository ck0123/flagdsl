# flagDSL rewrite of linear_attention_and_rnn/gdn/gdn_wy_fast.py
# V sets cross_flag(1), C waits cross_flag(1).
from v2.runtime.builtins import *

with SCOPE("V"):
    SET_CROSS_FLAG("MTE3", 1)

with SCOPE("C"):
    WAIT_CROSS_FLAG(1)
    for i in SERIAL(2):
        pass
    for i in SERIAL(2):
        pass
