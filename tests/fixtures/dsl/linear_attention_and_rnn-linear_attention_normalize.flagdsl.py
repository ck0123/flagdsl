# flagDSL rewrite of linear_attention_and_rnn/linear_attention_normalize.py
# Two C/V scope pairs, each with one set/wait cross_flag.
from v2.runtime.builtins import *

lb_num = 4
db_num = 4

# First C/V pair (workspace_1 normalization)
with SCOPE("C"):
    for i in SERIAL(lb_num):
        pass

with SCOPE("V"):
    for i in SERIAL(lb_num):
        pass

# Second C/V pair (workspace_3 normalization)
with SCOPE("C"):
    for i in SERIAL(db_num):
        pass
    SET_CROSS_FLAG("FIX", 0)

with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
