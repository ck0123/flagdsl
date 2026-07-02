# flagDSL rewrite of lightning_indexer/example_lightning_indexer.py
# Pattern: nested loops in C, single set_cross_flag at end of C, single wait in V.
from v2.runtime.builtins import *

N2 = 1
G = 1
S1 = 128
S2 = 128
BLOCK_M = 64
BLOCK_N = 64

cid, vid = 0, 0

with SCOPE("C"):
    BARRIER_ALL()
    for n2 in SERIAL(N2):
        for g in SERIAL(G):
            for m in SERIAL(S1 // BLOCK_M):
                for n in SERIAL(S2 // BLOCK_N):
                    BARRIER_ALL()
                    BARRIER_ALL()
                    BARRIER_ALL()
                    BARRIER_ALL()
                    BARRIER_ALL()
    SET_CROSS_FLAG("FIX", 0)

with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
    for s1_id in SERIAL(0, 1):
        BARRIER_ALL()
        for s2_id in SERIAL(1):
            BARRIER_ALL()
            BARRIER_ALL()
            for g_id in SERIAL(1):
                BARRIER_ALL()
                BARRIER_ALL()
                BARRIER_ALL()
                for inner in SERIAL(1):
                    BARRIER_ALL()
                    BARRIER_ALL()
