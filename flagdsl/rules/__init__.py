"""Rule registry. ALL_RULES is the single source of truth for which rules run."""
from .pairing import R1_SetWaitPair, R2_CrossFlagScopePair, R12_DeadWait
from .literals import R3_PipeLiteral, R4_EventIdRange
from .loop_order import R5_LoopEventIdAlternation, R6_LoopCrossFlagOrder, R7_PingPongSafety
from .address import R8_AnnotateNoOverlap, R9_AnnotateComplete, R10_Capacity
from .style import R11_ExcessiveBarrier, R13_ScopeNesting

ALL_RULES = [
    R1_SetWaitPair(),
    R2_CrossFlagScopePair(),
    R3_PipeLiteral(),
    R4_EventIdRange(),
    R5_LoopEventIdAlternation(),
    R6_LoopCrossFlagOrder(),
    R7_PingPongSafety(),
    R8_AnnotateNoOverlap(),
    R9_AnnotateComplete(),
    R10_Capacity(),
    R11_ExcessiveBarrier(),
    R12_DeadWait(),
    R13_ScopeNesting(),
]

__all__ = [
    "ALL_RULES",
    "R1_SetWaitPair", "R2_CrossFlagScopePair", "R12_DeadWait",
    "R3_PipeLiteral", "R4_EventIdRange",
    "R5_LoopEventIdAlternation", "R6_LoopCrossFlagOrder", "R7_PingPongSafety",
    "R8_AnnotateNoOverlap", "R9_AnnotateComplete", "R10_Capacity",
    "R11_ExcessiveBarrier", "R13_ScopeNesting",
]
