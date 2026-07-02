# flagDSL rewrite of causal_conv1d/causal_conv1d.py
# 12 flag ops. Pipeline loop with cur/nxt = i%2 /(i+1)%2 ping-pong.
from v2.runtime.builtins import *

num_tokens = 16
num_iterations = (num_tokens + 3) // 4  # = 4

# Pre-loop setup (kernel level, no scope)
SET_FLAG("mte3", "mte2", 0)
SET_FLAG("mte3", "mte2", 1)
WAIT_FLAG("mte3", "mte2", 0)

# Conditional init set_flag
if num_tokens > 0:
    SET_FLAG("mte2", "v", 0)

# Main pipeline loop
for i in SERIAL(num_iterations):
    cur = i % 2
    nxt = (i + 1) % 2

    if i < num_iterations - 1:
        WAIT_FLAG("mte3", "mte2", nxt)
        SET_FLAG("mte2", "v", nxt)

    WAIT_FLAG("mte2", "v", cur)

    SET_FLAG("v", "mte3", cur)
    WAIT_FLAG("v", "mte3", cur)

    SET_FLAG("mte3", "mte2", cur)

# Post-loop teardown
WAIT_FLAG("mte3", "mte2", 0)
WAIT_FLAG("mte3", "mte2", 1)
