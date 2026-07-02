# flagDSL rewrite of linear_attention_and_rnn/linear_attention_causal.py
# Pattern: per-work-item ping-pong, cross_flag(0) and cross_flag(1) alternate
# between C and V scopes.
from v2.runtime.builtins import *

B = 1
H = 1
C = 128
D = 512
core_num = 1
chunk_num = 4
VEC_NUM = 2

cid, vid = 0, 0

with SCOPE("C"):
    for work_idx in SERIAL(CEILDIV(B * H, core_num)):
        pid = work_idx * core_num + cid
        if pid < B * H:
            WAIT_CROSS_FLAG(1)
            for i in SERIAL(chunk_num):
                SET_CROSS_FLAG("FIX", 0)
                WAIT_CROSS_FLAG(1)

with SCOPE("V"):
    for work_idx in SERIAL(CEILDIV(B * H, core_num)):
        pid = work_idx * core_num + cid
        if pid < B * H:
            SET_CROSS_FLAG("MTE3", 1)
            for _i in SERIAL(chunk_num):
                WAIT_CROSS_FLAG(0)
                SET_CROSS_FLAG("MTE3", 1)
