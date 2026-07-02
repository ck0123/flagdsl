# flagDSL rewrite of chunk_gated_delta_rule/expert_chunk_gated_delta_rule.py
# 36 flag ops total. Key patterns:
# - C scope: set_flag/wait_flag with eid 0..5; cross_flag with SEM_WH_C2V/SEM_HUPD_C2V
# - V scope: set_flag/wait_flag with eid 2..10; cross_flag with SEM_H_V2C/SEM_VNEW_V2C
# - V scope has ping-pong: pid = i % 2; v_flag_pid = pid + 2; v_flag_next = next_pid + 2
# - Nested loops: NT_i outer, j inner (0/1)
# - Conditional: if i+1 < NT_i, set prefetch flag for next iter

from v2.runtime.builtins import *

# kernel params (defaults)
N, H, T_total, Hg, K, V = 1, 1, 64, 1, 16, 64
NT_max = 1
BT = 64
USE_G = True
STORE_FINAL_STATE = True
SAVE_NEW_VALUE = True

V_half = V // 2

SEM_WH_C2V = 0
SEM_VNEW_V2C = 2
SEM_HUPD_C2V = 4
SEM_H_V2C = 6

NT_i = 1  # ceildiv(T_len, BT)

# =================== C scope ===================
with SCOPE("C"):
    SET_FLAG("mte2", "m", 0)

    for i in SERIAL(NT_i):
        pid = i % 2
        next_pid = (i + 1) % 2

        if i + 1 < NT_i:
            SET_FLAG("mte2", "m", next_pid)

        WAIT_FLAG("mte2", "m", pid)

        for j in SERIAL(2):
            WAIT_CROSS_FLAG(SEM_H_V2C + j)
            SET_FLAG("mte2", "m", 2)
            WAIT_FLAG("mte2", "m", 2)
            SET_FLAG("m", "fix", 3)
            WAIT_FLAG("m", "fix", 3)
            SET_CROSS_FLAG("FIX", SEM_WH_C2V + j)

        for j in SERIAL(2):
            WAIT_CROSS_FLAG(SEM_VNEW_V2C + j)
            SET_FLAG("mte2", "m", 4)
            WAIT_FLAG("mte2", "m", 4)
            SET_FLAG("m", "fix", 5)
            WAIT_FLAG("m", "fix", 5)
            SET_CROSS_FLAG("FIX", SEM_HUPD_C2V + j)


# =================== V scope ===================
with SCOPE("V"):
    for j in SERIAL(2):
        pass

    SET_FLAG("mte2", "v", 2)

    for i in SERIAL(NT_i):
        pid = i % 2
        next_pid = (i + 1) % 2
        v_flag_pid = pid + 2
        v_flag_next = next_pid + 2

        if i + 1 < NT_i:
            for j in SERIAL(2):
                pass
            SET_FLAG("mte2", "v", v_flag_next)

        for j in SERIAL(2):
            SET_CROSS_FLAG("MTE3", SEM_H_V2C + j)

        for j in SERIAL(2):
            pass

        WAIT_FLAG("mte2", "v", v_flag_pid)

        for j in SERIAL(2):
            pass

            if USE_G:
                SET_FLAG("mte2", "v", 4)
                WAIT_FLAG("mte2", "v", 4)

            if SAVE_NEW_VALUE:
                SET_FLAG("v", "mte3", 6)
                WAIT_FLAG("v", "mte3", 6)

            if USE_G:
                pass
            else:
                pass

            SET_FLAG("mte3", "v", 7)
            WAIT_FLAG("mte3", "v", 7)

            SET_FLAG("v", "mte3", 8)
            WAIT_FLAG("v", "mte3", 8)

            SET_CROSS_FLAG("MTE3", SEM_VNEW_V2C + j)

        for j in SERIAL(2):
            WAIT_CROSS_FLAG(SEM_WH_C2V + j)
            SET_FLAG("mte2", "v", 5)
            WAIT_FLAG("mte2", "v", 5)

        for j in SERIAL(2):
            WAIT_CROSS_FLAG(SEM_HUPD_C2V + j)
            SET_FLAG("mte2", "v", 9)
            WAIT_FLAG("mte2", "v", 9)

        SET_FLAG("v", "mte3", 10)
        WAIT_FLAG("v", "mte3", 10)

        if STORE_FINAL_STATE:
            for j in SERIAL(2):
                pass
