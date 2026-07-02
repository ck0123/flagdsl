# flagDSL rewrite of simple_fusion/matmul_add_infer_scope.py
# Same pattern as matmul_add: C sets cross_flag, V waits.
from v2.runtime.builtins import *

with SCOPE("C"):
    SET_CROSS_FLAG("FIX", 0)

with SCOPE("V"):
    WAIT_CROSS_FLAG(0)
