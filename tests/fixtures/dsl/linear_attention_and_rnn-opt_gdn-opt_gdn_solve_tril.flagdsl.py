# flagDSL rewrite of linear_attention_and_rnn/opt_gdn/opt_gdn_solve_tril.py
# 40 flag ops. Three V/C scope pairs. Symbolic cross_flag ids (ii).
# Uses Python-native range() (not T.serial) so iter_ctx doesn't track these.
from v2.runtime.builtins import *

# === First V/C pair (workspace init) ===
with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)

# === Second V/C pair (forward solve) ===
with SCOPE("V"):
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)
    SET_CROSS_FLAG("MTE3", 0)
    # Note: original loop has 2 iterations but only 1 wait_cross_flag(1) total
    # (not per iter). We model as a single wait.
    WAIT_CROSS_FLAG(1)
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)

with SCOPE("C"):
    WAIT_CROSS_FLAG(0)
    SET_FLAG("fix", "mte2", 0)
    WAIT_FLAG("fix", "mte2", 0)
    SET_CROSS_FLAG("FIX", 1)

# === Third V/C pair (backward solve) ===
with SCOPE("V"):
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)
    SET_FLAG("mte2", "v", 0)
    WAIT_FLAG("mte2", "v", 0)
    SET_FLAG("v", "mte3", 0)
    WAIT_FLAG("v", "mte3", 0)
    SET_CROSS_FLAG("MTE3", 2)
    for ii in range(2):
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        SET_FLAG("mte2", "v", 0)
        WAIT_FLAG("mte2", "v", 0)
        SET_FLAG("v", "mte3", 0)
        WAIT_FLAG("v", "mte3", 0)
        SET_CROSS_FLAG("MTE3", ii)

with SCOPE("C"):
    WAIT_CROSS_FLAG(2)
    for ii in range(2):
        WAIT_CROSS_FLAG(ii)
        SET_FLAG("fix", "mte2", 0)
        WAIT_FLAG("fix", "mte2", 0)
    SET_FLAG("fix", "mte2", 0)
    WAIT_FLAG("fix", "mte2", 0)
    SET_FLAG("fix", "mte2", 0)
    WAIT_FLAG("fix", "mte2", 0)
