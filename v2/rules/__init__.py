"""Rule registry. Each rule runs over trace (list[TraceEvent]) and returns Violations."""
from .r2_cross_flag_pair import R2_CrossFlagPairCount
from .r12_intra_flag_pair import R12_IntraFlagPairCount
from .r14_scope_pipe_legality import (
    R14_IntraFlagScopeLegality,
    R15_CrossFlagPipeLegality,
)
from .r16_flag_state_iter import R16_FlagStateIter


ALL_RULES = [
    R2_CrossFlagPairCount(),
    R12_IntraFlagPairCount(),
    R14_IntraFlagScopeLegality(),
    R15_CrossFlagPipeLegality(),
    R16_FlagStateIter(),
]

__all__ = [
    "ALL_RULES",
    "R2_CrossFlagPairCount",
    "R12_IntraFlagPairCount",
    "R14_IntraFlagScopeLegality",
    "R15_CrossFlagPipeLegality",
    "R16_FlagStateIter",
]
