from v2.runtime.builtins import *
import os
import sys

def _is_simulator():
    pass
NUM_HEADS = 32
KV_HEADS = 8
GROUP_SIZE = NUM_HEADS // KV_HEADS
D = 128
BEAM_SIZE = 128
KV_LEN = 1024
BLOCK_N = 128
STACK_NUM = 4
HALF_STACK = STACK_NUM // 2
EFFECTIVE_BLOCK_N = BLOCK_N * STACK_NUM
HALF_BLOCK_N = BLOCK_N * HALF_STACK
BM = 128
NUM_CORES = 1  # placeholder (orig used stripped module)
UNSHARED_CORES = 4
SHARED_CORES = NUM_CORES - UNSHARED_CORES
UNSHARED_BEAM = BEAM_SIZE
DECODE_STEP = 4
REQUEST_BATCH = 1
BEAMS_PER_REQUEST = BEAM_SIZE // REQUEST_BATCH
SHARED_BM = BM
UNSHARED_Q_TILE = 128
UNSHARED_KV_TILE = 256
FLOAT_BLOCK_SIZE = 8
TOTAL_UNSHARED_GROUPS = UNSHARED_BEAM * KV_HEADS
_max_groups = min(UNSHARED_Q_TILE // GROUP_SIZE, UNSHARED_KV_TILE // DECODE_STEP)
_max_groups = 1
UNSHARED_GROUPS_PER_TASK = _max_groups
UNSHARED_BEAMS_PER_TASK = UNSHARED_GROUPS_PER_TASK // KV_HEADS
Q_BATCH = UNSHARED_GROUPS_PER_TASK * GROUP_SIZE
KV_BATCH = UNSHARED_GROUPS_PER_TASK * DECODE_STEP
UNSHARED_GROUPS_PER_REQUEST = BEAMS_PER_REQUEST * KV_HEADS
MAX_REQUEST_NUM = REQUEST_BATCH
TOTAL_UNSHARED_TASKS = TOTAL_UNSHARED_GROUPS // UNSHARED_GROUPS_PER_TASK
TASKS_PER_CORE = (TOTAL_UNSHARED_TASKS + UNSHARED_CORES - 1) // UNSHARED_CORES
UB_ALIGN_ELEMS = FLOAT_BLOCK_SIZE
PRE_LAUNCH = 2
TASKQUE_SLOTS = PRE_LAUNCH + 1
BUILD_TAG = 'target_qhead_parallel_stack4_direct_unshared_o_v37_light_spo_slots'
WARMUP_RUNS = 3
NUM_RUNS = 10
pass  # stripped: tilelang.disable_cache()
VEC_NUM = 2
if BM % VEC_NUM != 0:
    pass
v_p = BM // VEC_NUM
if v_p < UB_ALIGN_ELEMS:
    pass
SHARED_S_UB_ELEMS = 8192
SHARED_S_ROWS = min(SHARED_S_UB_ELEMS // EFFECTIVE_BLOCK_N, v_p)
SHARED_S_ROW_TILES = v_p // SHARED_S_ROWS
MERGE_ROW_TILE = 64
MERGE_BEAMS_PER_TILE = MERGE_ROW_TILE // NUM_HEADS
MERGE_WORKERS = NUM_CORES * VEC_NUM
MERGE_TOTAL_TILES = BEAM_SIZE // MERGE_BEAMS_PER_TILE
MERGE_TILES_PER_WORKER = (MERGE_TOTAL_TILES + MERGE_WORKERS - 1) // MERGE_WORKERS
SHARED_SOFTMAX_DB = 2
SHARED_RESCALE_EVENT = 2
MERGE_BRCB_REPEAT = MERGE_ROW_TILE // UB_ALIGN_ELEMS
MERGE_FLOAT_VECTOR_ELEMS = 64
MERGE_FLOAT_MASK = 18446744073709551615
SHARED_S_BRCB_REPEAT = SHARED_S_ROWS // UB_ALIGN_ELEMS
SHARED_S_VECTOR_ELEMS = 64
SHARED_O_VECTOR_ELEMS = 64
SHARED_GMGL_BRCB_REPEAT = v_p // UB_ALIGN_ELEMS
UNSHARED_VECTOR_ELEMS = 64
UNSHARED_V_ROWS = Q_BATCH // VEC_NUM
UNSHARED_BRCB_REPEAT = UNSHARED_V_ROWS // UB_ALIGN_ELEMS
UNSHARED_GROUPS_PER_VEC = UNSHARED_GROUPS_PER_TASK // VEC_NUM
UNSHARED_BEAMS_PER_VEC = UNSHARED_GROUPS_PER_VEC // KV_HEADS
UNSHARED_KV_COPY_CHUNKS = UNSHARED_GROUPS_PER_TASK
UNSHARED_KV_ROWS_PER_COPY = KV_BATCH // UNSHARED_KV_COPY_CHUNKS
UNSHARED_QK_READY_BASE = 4
UNSHARED_SOFTMAX_READY_BASE = 7
UNSHARED_STAGE_RELEASE_BASE = 10
SHARED_QK_READY_BASE = 0
SHARED_V_READY_BASE = 1
SHARED_PV_READY_BASE = 2
SHARED_S_SLOTS = TASKQUE_SLOTS
SHARED_P_SLOTS = TASKQUE_SLOTS
SHARED_O_SLOTS = TASKQUE_SLOTS
SHARED_KV_TILES = KV_LEN // EFFECTIVE_BLOCK_N
SHARED_BLOCKS_PER_BATCH = KV_LEN // BLOCK_N
SHARED_CACHE_BLOCKS = REQUEST_BATCH * SHARED_BLOCKS_PER_BATCH
if BEAMS_PER_REQUEST % BM != 0:
    pass
SHARED_BEAM_CHUNKS_PER_REQUEST = (BEAMS_PER_REQUEST + BM - 1) // BM
SHARED_BEAM_CHUNKS = REQUEST_BATCH * SHARED_BEAM_CHUNKS_PER_REQUEST
SHARED_Q_HEADS_PER_TILE = 1
SHARED_Q_TILES_PER_KV_HEAD = GROUP_SIZE // SHARED_Q_HEADS_PER_TILE
SHARED_BEAM_KV_PAIRS = SHARED_BEAM_CHUNKS * KV_HEADS
SHARED_TOTAL_PAIRS = SHARED_BEAM_KV_PAIRS * SHARED_Q_TILES_PER_KV_HEAD
SHARED_RESIDENT_GROUPS = SHARED_BEAM_KV_PAIRS
SHARED_RESIDENT_GROUPS_PER_CORE = (SHARED_RESIDENT_GROUPS + SHARED_CORES - 1) // SHARED_CORES
SHARED_ACTIVE_RESIDENT_CORES = min(SHARED_RESIDENT_GROUPS, SHARED_CORES)
SHARED_CURRENT_KV_LOAD_UNITS = SHARED_TOTAL_PAIRS * SHARED_KV_TILES * STACK_NUM
SHARED_QGROUP_KV_LOAD_UNITS = SHARED_RESIDENT_GROUPS * SHARED_KV_TILES * STACK_NUM
SHARED_PAIRS_PER_CORE = (SHARED_TOTAL_PAIRS + SHARED_CORES - 1) // SHARED_CORES
SHARED_TASKS_PER_CORE = SHARED_PAIRS_PER_CORE * SHARED_KV_TILES
SHARED_PIPE_STEPS = SHARED_TASKS_PER_CORE + PRE_LAUNCH
dtype = 'bfloat16'
TORCH_DTYPE = 1  # placeholder (orig used stripped module)
accum_dtype = 'float'
sm_scale = (1.0 / D) ** 0.5
q_shape = [BEAM_SIZE, NUM_HEADS, D]
q_unshared_shape = [BEAM_SIZE * NUM_HEADS, D]
k_shared_shape = [SHARED_CACHE_BLOCKS * BLOCK_N, KV_HEADS, D]
v_shared_shape = [SHARED_CACHE_BLOCKS * BLOCK_N, KV_HEADS, D]
MERGE_ROWS = BEAM_SIZE * NUM_HEADS
o_shape = [MERGE_ROWS, D]
k_unshared_shape = [MAX_REQUEST_NUM * UNSHARED_GROUPS_PER_REQUEST * DECODE_STEP, D]
v_unshared_shape = [MAX_REQUEST_NUM * UNSHARED_GROUPS_PER_REQUEST * DECODE_STEP, D]
unshared_block_table_shape = [REQUEST_BATCH]
shared_kv_lens_shape = [REQUEST_BATCH]
decode_step_shape = [1]
pass_configs = 1  # placeholder (orig used stripped module)
acc_s_ub = DUMMY
unshared_mask = DUMMY
def xattention():
    block_num = NUM_CORES
    def main(Q, K_shared, V_shared, Output, s_buf, p_buf, o_buf, K_unshared, V_unshared, Q_unshared_flat, shared_O_merge_ws, shared_gm_merge_ws, shared_gl_merge_ws, unshared_O_ws, unshared_gm_ws, unshared_gl_ws, shared_O_merge_flat, shared_gm_merge_flat, shared_gl_merge_flat, unshared_O_flat, unshared_gm_flat, unshared_gl_flat, block_mask_ws, unshared_block_table, shared_kv_lens, decode_step):
        cid, vid = 0, 0
        shared_c_pair_slot0 = 0
        shared_c_pair_slot1 = 0
        shared_c_pair_slot2 = 0
        shared_c_k_slot0 = 0
        shared_c_k_slot1 = 0
        shared_c_k_slot2 = 0
        shared_c_kv_head_slot0 = 0
        shared_c_kv_head_slot1 = 0
        shared_c_kv_head_slot2 = 0
        shared_pv_pair_cur = 0
        shared_pv_k_cur = 0
        shared_pv_kv_head_cur = 0
        shared_v_pair_slot0 = 0
        shared_v_pair_slot1 = 0
        shared_v_pair_slot2 = 0
        shared_v_k_slot0 = 0
        shared_v_k_slot1 = 0
        shared_v_k_slot2 = 0
        shared_v_beam_chunk_slot0 = 0
        shared_v_beam_chunk_slot1 = 0
        shared_v_beam_chunk_slot2 = 0
        shared_v_head_slot0 = 0
        shared_v_head_slot1 = 0
        shared_v_head_slot2 = 0
        shared_add_pair_cur = 0
        shared_add_k_cur = 0
        shared_add_beam_chunk_cur = 0
        shared_add_head_cur = 0
        if cid < SHARED_CORES:
            shared_local_pair_count = (SHARED_TOTAL_PAIRS + SHARED_CORES - 1 - cid) // SHARED_CORES
            shared_local_real_steps = shared_local_pair_count * SHARED_KV_TILES
            shared_local_total_steps = shared_local_real_steps + PRE_LAUNCH
            for _shared_launch in range(1):
                with SCOPE('C'):
                    for init_mte_event in SERIAL(4):
                        SET_FLAG('MTE1', 'MTE2', init_mte_event)
                    for init_m_event in SERIAL(2):
                        SET_FLAG('M', 'MTE1', 3 + init_m_event)
                        SET_FLAG('FIX', 'M', 5 + init_m_event)
                    for pipe_step in SERIAL(SHARED_PIPE_STEPS):
                        current_stage = pipe_step % TASKQUE_SLOTS
                        delayed_stage = (current_stage + 1) % TASKQUE_SLOTS
                        if pipe_step < shared_local_real_steps:
                            task_idx = pipe_step
                            task_pair_loop = task_idx // SHARED_KV_TILES
                            task_k = task_idx % SHARED_KV_TILES
                            task_pair_idx = cid + task_pair_loop * SHARED_CORES
                            side = current_stage
                            s_slot = task_idx % SHARED_S_SLOTS
                            if side == 0:
                                shared_c_pair_slot0 = SHARED_TOTAL_PAIRS
                                shared_c_k_slot0 = task_k
                            if side == 1:
                                shared_c_pair_slot1 = SHARED_TOTAL_PAIRS
                                shared_c_k_slot1 = task_k
                            if side == 2:
                                shared_c_pair_slot2 = SHARED_TOTAL_PAIRS
                                shared_c_k_slot2 = task_k
                            if task_pair_idx < SHARED_TOTAL_PAIRS:
                                task_beam_kv_idx = task_pair_idx // SHARED_Q_TILES_PER_KV_HEAD
                                task_q_tile = task_pair_idx - task_beam_kv_idx * SHARED_Q_TILES_PER_KV_HEAD
                                task_beam_chunk = task_beam_kv_idx // KV_HEADS
                                task_request_idx = task_beam_chunk // SHARED_BEAM_CHUNKS_PER_REQUEST
                                task_kv_head_idx = task_beam_kv_idx - task_beam_chunk * KV_HEADS
                                task_head_idx = task_kv_head_idx * GROUP_SIZE + task_q_tile * SHARED_Q_HEADS_PER_TILE
                                if side == 0:
                                    shared_c_pair_slot0 = task_pair_idx
                                    shared_c_kv_head_slot0 = task_kv_head_idx
                                if side == 1:
                                    shared_c_pair_slot1 = task_pair_idx
                                    shared_c_kv_head_slot1 = task_kv_head_idx
                                if side == 2:
                                    shared_c_pair_slot2 = task_pair_idx
                                    shared_c_kv_head_slot2 = task_kv_head_idx
                                if task_k == 0:
                                    WAIT_FLAG('MTE1', 'MTE2', 2)
                                WAIT_FLAG('MTE1', 'MTE2', 0)
                                SET_FLAG('MTE2', 'MTE1', 0)
                                WAIT_FLAG('MTE1', 'MTE2', 1)
                                SET_FLAG('MTE2', 'MTE1', 1)
                                WAIT_FLAG('MTE2', 'MTE1', 0)
                                WAIT_FLAG('M', 'MTE1', 3)
                                WAIT_FLAG('FIX', 'M', 5)
                                SET_FLAG('MTE1', 'MTE2', 0)
                                SET_FLAG('MTE1', 'M', 3)
                                WAIT_FLAG('MTE1', 'M', 3)
                                SET_FLAG('M', 'MTE1', 3)
                                SET_FLAG('M', 'FIX', 5)
                                WAIT_FLAG('MTE1', 'MTE2', 0)
                                SET_FLAG('MTE2', 'MTE1', 0)
                                WAIT_FLAG('MTE2', 'MTE1', 1)
                                WAIT_FLAG('M', 'MTE1', 4)
                                WAIT_FLAG('FIX', 'M', 6)
                                SET_FLAG('MTE1', 'MTE2', 1)
                                SET_FLAG('MTE1', 'M', 4)
                                WAIT_FLAG('MTE1', 'M', 4)
                                SET_FLAG('M', 'MTE1', 4)
                                SET_FLAG('M', 'FIX', 6)
                                WAIT_FLAG('MTE1', 'MTE2', 1)
                                SET_FLAG('MTE2', 'MTE1', 1)
                                WAIT_FLAG('M', 'FIX', 5)
                                SET_FLAG('FIX', 'M', 5)
                                WAIT_FLAG('MTE2', 'MTE1', 0)
                                WAIT_FLAG('M', 'MTE1', 3)
                                WAIT_FLAG('FIX', 'M', 5)
                                SET_FLAG('MTE1', 'MTE2', 0)
                                SET_FLAG('MTE1', 'M', 3)
                                WAIT_FLAG('MTE1', 'M', 3)
                                SET_FLAG('M', 'MTE1', 3)
                                SET_FLAG('M', 'FIX', 5)
                                WAIT_FLAG('M', 'FIX', 6)
                                SET_FLAG('FIX', 'M', 6)
                                WAIT_FLAG('MTE2', 'MTE1', 1)
                                WAIT_FLAG('M', 'MTE1', 4)
                                WAIT_FLAG('FIX', 'M', 6)
                                SET_FLAG('MTE1', 'MTE2', 1)
                                SET_FLAG('MTE1', 'M', 4)
                                WAIT_FLAG('MTE1', 'M', 4)
                                SET_FLAG('M', 'MTE1', 4)
                                SET_FLAG('M', 'FIX', 6)
                                WAIT_FLAG('M', 'FIX', 5)
                                SET_FLAG('FIX', 'M', 5)
                                WAIT_FLAG('M', 'FIX', 6)
                                SET_FLAG('FIX', 'M', 6)
                                if task_k == SHARED_KV_TILES - 1:
                                    SET_FLAG('MTE1', 'MTE2', 2)
                                SET_CROSS_FLAG('FIX', SHARED_QK_READY_BASE, 2)
                        if pipe_step >= PRE_LAUNCH and pipe_step < shared_local_total_steps:
                            pv_task_idx = pipe_step - PRE_LAUNCH
                            p_slot = pv_task_idx % SHARED_P_SLOTS
                            o_slot = pv_task_idx % SHARED_O_SLOTS
                            pv_side = delayed_stage
                            shared_pv_pair_cur = SHARED_TOTAL_PAIRS
                            if pv_side == 0:
                                shared_pv_pair_cur = shared_c_pair_slot0
                                shared_pv_k_cur = shared_c_k_slot0
                                shared_pv_kv_head_cur = shared_c_kv_head_slot0
                            if pv_side == 1:
                                shared_pv_pair_cur = shared_c_pair_slot1
                                shared_pv_k_cur = shared_c_k_slot1
                                shared_pv_kv_head_cur = shared_c_kv_head_slot1
                            if pv_side == 2:
                                shared_pv_pair_cur = shared_c_pair_slot2
                                shared_pv_k_cur = shared_c_k_slot2
                                shared_pv_kv_head_cur = shared_c_kv_head_slot2
                            if shared_pv_pair_cur < SHARED_TOTAL_PAIRS:
                                shared_pv_beam_kv_idx = shared_pv_pair_cur // SHARED_Q_TILES_PER_KV_HEAD
                                shared_pv_beam_chunk = shared_pv_beam_kv_idx // KV_HEADS
                                shared_pv_request_idx = shared_pv_beam_chunk // SHARED_BEAM_CHUNKS_PER_REQUEST
                                WAIT_FLAG('MTE1', 'MTE2', 3)
                                for chunk in SERIAL(STACK_NUM):
                                    pass
                                SET_FLAG('MTE2', 'MTE1', 3)
                                WAIT_CROSS_FLAG(SHARED_V_READY_BASE)
                                WAIT_FLAG('FIX', 'M', 5)
                                WAIT_FLAG('MTE2', 'MTE1', 3)
                                for chunk in SERIAL(STACK_NUM):
                                    mma_slot = chunk % 2
                                    WAIT_FLAG('MTE1', 'MTE2', mma_slot)
                                    SET_FLAG('MTE2', 'MTE1', mma_slot)
                                    WAIT_FLAG('MTE2', 'MTE1', mma_slot)
                                    WAIT_FLAG('M', 'MTE1', 3 + mma_slot)
                                    SET_FLAG('MTE1', 'MTE2', mma_slot)
                                    SET_FLAG('MTE1', 'M', 3 + mma_slot)
                                    WAIT_FLAG('MTE1', 'M', 3 + mma_slot)
                                    SET_FLAG('M', 'MTE1', 3 + mma_slot)
                                SET_FLAG('MTE1', 'MTE2', 3)
                                SET_FLAG('M', 'FIX', 5)
                                WAIT_FLAG('M', 'FIX', 5)
                                SET_FLAG('FIX', 'M', 5)
                                SET_CROSS_FLAG('FIX', SHARED_PV_READY_BASE, 2)
                    for final_m_event in SERIAL(2):
                        WAIT_FLAG('M', 'MTE1', 3 + final_m_event)
                        WAIT_FLAG('FIX', 'M', 5 + final_m_event)
                    for final_mte_event in SERIAL(4):
                        WAIT_FLAG('MTE1', 'MTE2', final_mte_event)
                with SCOPE('V'):
                    for init_v_event in SERIAL(3):
                        SET_FLAG('V', 'MTE2', init_v_event)
                    for init_store_event in SERIAL(4):
                        SET_FLAG('MTE3', 'V', init_store_event)
                    for loop_idx in SERIAL(SHARED_PIPE_STEPS):
                        current_stage = loop_idx % TASKQUE_SLOTS
                        delayed_stage = (current_stage + 1) % TASKQUE_SLOTS
                        if loop_idx < shared_local_real_steps:
                            task_idx = loop_idx
                            task_pair_loop = task_idx // SHARED_KV_TILES
                            task_k = task_idx % SHARED_KV_TILES
                            task_pair_idx = cid + task_pair_loop * SHARED_CORES
                            side = current_stage
                            s_slot = task_idx % SHARED_S_SLOTS
                            p_slot = task_idx % SHARED_P_SLOTS
                            o_slot = task_idx % SHARED_O_SLOTS
                            if side == 0:
                                shared_v_pair_slot0 = SHARED_TOTAL_PAIRS
                                shared_v_k_slot0 = task_k
                            if side == 1:
                                shared_v_pair_slot1 = SHARED_TOTAL_PAIRS
                                shared_v_k_slot1 = task_k
                            if side == 2:
                                shared_v_pair_slot2 = SHARED_TOTAL_PAIRS
                                shared_v_k_slot2 = task_k
                            if task_pair_idx < SHARED_TOTAL_PAIRS:
                                task_beam_kv_idx = task_pair_idx // SHARED_Q_TILES_PER_KV_HEAD
                                task_q_tile = task_pair_idx - task_beam_kv_idx * SHARED_Q_TILES_PER_KV_HEAD
                                task_beam_chunk = task_beam_kv_idx // KV_HEADS
                                task_request_idx = task_beam_chunk // SHARED_BEAM_CHUNKS_PER_REQUEST
                                task_kv_head_idx = task_beam_kv_idx - task_beam_chunk * KV_HEADS
                                task_head_idx = task_kv_head_idx * GROUP_SIZE + task_q_tile * SHARED_Q_HEADS_PER_TILE
                                if side == 0:
                                    shared_v_pair_slot0 = task_pair_idx
                                    shared_v_beam_chunk_slot0 = task_beam_chunk
                                    shared_v_head_slot0 = task_head_idx
                                if side == 1:
                                    shared_v_pair_slot1 = task_pair_idx
                                    shared_v_beam_chunk_slot1 = task_beam_chunk
                                    shared_v_head_slot1 = task_head_idx
                                if side == 2:
                                    shared_v_pair_slot2 = task_pair_idx
                                    shared_v_beam_chunk_slot2 = task_beam_chunk
                                    shared_v_head_slot2 = task_head_idx
                                if task_k == 0:
                                    WAIT_FLAG('mte3', 'v', 3)
                                    pass  # stripped: T.tile.fill(sumexp, 0.0)
                                    pass  # stripped: T.tile.fill(sumexp_tiles, 0.0)
                                    pass  # stripped: T.tile.fill(m_i, -2.0 ** 30)
                                    pass  # stripped: T.tile.fill(m_i_tiles, -2.0 ** 30)
                                PIPE_BARRIER('v')
                                PIPE_BARRIER('v')
                                WAIT_CROSS_FLAG(SHARED_QK_READY_BASE)
                                for row_pipe in SERIAL(SHARED_S_ROW_TILES + 1):
                                    if row_pipe < SHARED_S_ROW_TILES:
                                        load_side = row_pipe % SHARED_SOFTMAX_DB
                                        load_row_offset = vid * v_p + row_pipe * SHARED_S_ROWS
                                        WAIT_FLAG('v', 'mte2', load_side)
                                        SET_FLAG('mte2', 'v', load_side)
                                    if row_pipe >= 1:
                                        row_tile = row_pipe - 1
                                        compute_side = row_tile % SHARED_SOFTMAX_DB
                                        row_offset = vid * v_p + row_tile * SHARED_S_ROWS
                                        WAIT_FLAG('mte2', 'v', compute_side)
                                        pass  # stripped: T.tile.mul(acc_s_ub[compute_side, :, :], acc_s_ub[compute_si
                                        if (task_k + 1) * EFFECTIVE_BLOCK_N > shared_kv_lens[task_request_idx]:
                                            for mask_row in SERIAL(SHARED_S_ROWS):
                                                for mask_col in SERIAL(EFFECTIVE_BLOCK_N):
                                                    shared_kv_col = task_k * EFFECTIVE_BLOCK_N + mask_col
                                                    if shared_kv_col >= shared_kv_lens[task_request_idx]:
                                                        acc_s_ub[compute_side, mask_row, mask_col] = -2.0 ** 30
                                        PIPE_BARRIER('v')
                                        pass  # stripped: T.tile.max(m_i_next[0, :, :], m_i_tiles[row_tile, :, :], sum
                                        PIPE_BARRIER('v')
                                        PIPE_BARRIER('v')
                                        if task_k > 0:
                                            pass  # stripped: T.tile.sub(m_i_prev_chunk_tiles[row_tile, :, :], m_i_prev_ch
                                            pass  # stripped: T.tile.exp(m_i_prev_chunk_tiles[row_tile, :, :], m_i_prev_ch
                                            PIPE_BARRIER('v')
                                            pass  # stripped: T.tile.mul(sumexp_tiles[row_tile, :, :], sumexp_tiles[row_ti
                                            PIPE_BARRIER('v')
                                        pass  # stripped: T.tile.brcb_experiment(shared_s_brcb_buf, m_i_next, SHARED_S
                                        PIPE_BARRIER('v')
                                        for sub_chunk in SERIAL(EFFECTIVE_BLOCK_N // SHARED_S_VECTOR_ELEMS):
                                            sub_col = sub_chunk * SHARED_S_VECTOR_ELEMS
                                            pass  # stripped: T.tile.row_expand_sub_experiment(acc_s_ub[compute_side, :, s
                                        pass  # stripped: T.tile.exp(acc_s_ub[compute_side, :, :], acc_s_ub[compute_si
                                        PIPE_BARRIER('v')
                                        PIPE_BARRIER('v')
                                        pass  # stripped: T.tile.add(sumexp_tiles[row_tile, :, :], sumexp_tiles[row_ti
                                        PIPE_BARRIER('v')
                                        WAIT_FLAG('mte3', 'v', compute_side)
                                        SET_FLAG('v', 'mte2', compute_side)
                                        SET_FLAG('v', 'mte3', compute_side)
                                        WAIT_FLAG('v', 'mte3', compute_side)
                                        SET_FLAG('mte3', 'v', compute_side)
                                pass  # stripped: T.tile.sub(m_i_prev, m_i_prev, m_i)
                                pass  # stripped: T.tile.exp(m_i_prev, m_i_prev)
                                PIPE_BARRIER('v')
                                PIPE_BARRIER('v')
                                if task_k == SHARED_KV_TILES - 1:
                                    pass  # stripped: T.tile.brcb_experiment(shared_gm_store_buf, m_i, SHARED_GMGL
                                    pass  # stripped: T.tile.brcb_experiment(shared_gl_store_buf, sumexp, SHARED_G
                                    PIPE_BARRIER('v')
                                    SET_FLAG('v', 'mte3', 3)
                                    WAIT_FLAG('v', 'mte3', 3)
                                    SET_FLAG('mte3', 'v', 3)
                                SET_CROSS_FLAG('MTE3', SHARED_V_READY_BASE, 2)
                        if loop_idx >= PRE_LAUNCH and loop_idx < shared_local_total_steps:
                            rescale_task_idx = loop_idx - PRE_LAUNCH
                            o_slot = rescale_task_idx % SHARED_O_SLOTS
                            add_side = delayed_stage
                            shared_add_pair_cur = SHARED_TOTAL_PAIRS
                            if add_side == 0:
                                shared_add_pair_cur = shared_v_pair_slot0
                                shared_add_k_cur = shared_v_k_slot0
                                shared_add_beam_chunk_cur = shared_v_beam_chunk_slot0
                                shared_add_head_cur = shared_v_head_slot0
                            if add_side == 1:
                                shared_add_pair_cur = shared_v_pair_slot1
                                shared_add_k_cur = shared_v_k_slot1
                                shared_add_beam_chunk_cur = shared_v_beam_chunk_slot1
                                shared_add_head_cur = shared_v_head_slot1
                            if add_side == 2:
                                shared_add_pair_cur = shared_v_pair_slot2
                                shared_add_k_cur = shared_v_k_slot2
                                shared_add_beam_chunk_cur = shared_v_beam_chunk_slot2
                                shared_add_head_cur = shared_v_head_slot2
                            if shared_add_pair_cur < SHARED_TOTAL_PAIRS:
                                add_k = shared_add_k_cur
                                add_beam_chunk = shared_add_beam_chunk_cur
                                add_head_idx = shared_add_head_cur
                                WAIT_CROSS_FLAG(SHARED_PV_READY_BASE)
                                WAIT_FLAG('v', 'mte2', SHARED_RESCALE_EVENT)
                                SET_FLAG('mte2', 'v', SHARED_RESCALE_EVENT)
                                WAIT_FLAG('mte2', 'v', SHARED_RESCALE_EVENT)
                                if add_k == 0:
                                    WAIT_FLAG('mte3', 'v', 2)
                                    pass  # stripped: T.tile.fill(shared_O_ub[0, :, :], 0.0)
                                else:
                                    PIPE_BARRIER('v')
                                    pass  # stripped: T.tile.brcb_experiment(shared_m_broadcast_buf, m_i_prev, SHA
                                    PIPE_BARRIER('v')
                                    for o_chunk in SERIAL(D // SHARED_O_VECTOR_ELEMS):
                                        o_col = o_chunk * SHARED_O_VECTOR_ELEMS
                                        pass  # stripped: T.tile.row_expand_mul_experiment(shared_O_ub[0, :, o_col:o_c
                                    PIPE_BARRIER('v')
                                pass  # stripped: T.tile.add(shared_O_ub[0, :, :], shared_O_ub[0, :, :], acc_o
                                PIPE_BARRIER('v')
                                SET_FLAG('v', 'mte2', SHARED_RESCALE_EVENT)
                                if add_k == SHARED_KV_TILES - 1:
                                    SET_FLAG('v', 'mte3', 2)
                                    WAIT_FLAG('v', 'mte3', 2)
                                    SET_FLAG('mte3', 'v', 2)
                                PIPE_BARRIER('v')
                    for final_mte3_event in SERIAL(4):
                        WAIT_FLAG('mte3', 'v', final_mte3_event)
                    for final_mte2_event in SERIAL(3):
                        WAIT_FLAG('v', 'mte2', final_mte2_event)
        else:
            unshared_cid = cid - SHARED_CORES
            with SCOPE('V'):
                SET_FLAG('mte2', 'v', 1)
                WAIT_FLAG('mte2', 'v', 1)
                if decode_step[0] < DECODE_STEP:
                    for mask_row in SERIAL(UNSHARED_V_ROWS):
                        unshared_mask_group = (vid * UNSHARED_V_ROWS + mask_row) // GROUP_SIZE
                        for mask_col in SERIAL(DECODE_STEP):
                            if mask_col >= decode_step[0]:
                                unshared_mask[mask_row, unshared_mask_group * DECODE_STEP + mask_col] = -10000000000.0
                SET_FLAG('v', 'mte2', 0)
            with SCOPE('C'):
                for init_mte_event in SERIAL(2):
                    SET_FLAG('MTE1', 'MTE2', init_mte_event)
                for init_m_event in SERIAL(2):
                    SET_FLAG('M', 'MTE1', 3 + init_m_event)
                    SET_FLAG('FIX', 'M', 5 + init_m_event)
                for i in SERIAL(TASKS_PER_CORE + PRE_LAUNCH):
                    side = i % TASKQUE_SLOTS
                    prev_side = (i - PRE_LAUNCH) % TASKQUE_SLOTS
                    task_idx = unshared_cid + i * UNSHARED_CORES
                    group_base = task_idx * UNSHARED_GROUPS_PER_TASK
                    task_group_base = IF_THEN_ELSE(task_idx < TOTAL_UNSHARED_TASKS, group_base, 0)
                    beam_base = task_group_base // KV_HEADS
                    request_idx = task_group_base // UNSHARED_GROUPS_PER_REQUEST
                    group_in_request = task_group_base - request_idx * UNSHARED_GROUPS_PER_REQUEST
                    kv_row_base = (unshared_block_table[request_idx] * UNSHARED_GROUPS_PER_REQUEST + group_in_request) * DECODE_STEP
                    prev_i = i - PRE_LAUNCH
                    prev_task_idx = unshared_cid + prev_i * UNSHARED_CORES
                    prev_group_base = prev_task_idx * UNSHARED_GROUPS_PER_TASK
                    prev_task_group_base = IF_THEN_ELSE(i >= PRE_LAUNCH, IF_THEN_ELSE(prev_task_idx < TOTAL_UNSHARED_TASKS, prev_group_base, 0), 0)
                    prev_request_idx = prev_task_group_base // UNSHARED_GROUPS_PER_REQUEST
                    prev_group_in_request = prev_task_group_base - prev_request_idx * UNSHARED_GROUPS_PER_REQUEST
                    if i < TASKS_PER_CORE:
                        WAIT_FLAG('MTE1', 'MTE2', 0)
                        q_row_base = beam_base * NUM_HEADS
                        mma_slot = side % 2
                        SET_FLAG('MTE2', 'MTE1', 0)
                        WAIT_FLAG('MTE2', 'MTE1', 0)
                        WAIT_FLAG('M', 'MTE1', 3 + mma_slot)
                        SET_FLAG('MTE2', 'MTE1', 0)
                        WAIT_FLAG('MTE2', 'MTE1', 0)
                        WAIT_FLAG('FIX', 'M', 5 + mma_slot)
                        SET_FLAG('MTE1', 'MTE2', 0)
                        SET_FLAG('MTE1', 'M', 3 + mma_slot)
                        WAIT_FLAG('MTE1', 'M', 3 + mma_slot)
                        PIPE_BARRIER('m')
                        SET_FLAG('M', 'MTE1', 3 + mma_slot)
                        SET_FLAG('M', 'FIX', 5 + mma_slot)
                        WAIT_FLAG('M', 'FIX', 5 + mma_slot)
                        if i >= TASKQUE_SLOTS:
                            WAIT_CROSS_FLAG(UNSHARED_STAGE_RELEASE_BASE + side)
                        SET_FLAG('FIX', 'M', 5 + mma_slot)
                        SET_FLAG('FIX', 'M', 2)
                        WAIT_FLAG('FIX', 'M', 2)
                        SET_FLAG('M', 'FIX', 2)
                        WAIT_FLAG('M', 'FIX', 2)
                        SET_CROSS_FLAG('FIX', UNSHARED_QK_READY_BASE + side)
                    if i >= PRE_LAUNCH:
                        pv_mte_event = prev_side % 2
                        WAIT_FLAG('MTE1', 'MTE2', pv_mte_event)
                        prev_kv_row_base = (unshared_block_table[prev_request_idx] * UNSHARED_GROUPS_PER_REQUEST + prev_group_in_request) * DECODE_STEP
                        WAIT_CROSS_FLAG(UNSHARED_SOFTMAX_READY_BASE + prev_side)
                        mma_slot = prev_side % 2
                        pv_l0c_slot = prev_side % 2
                        pv_fix_event = 5 + pv_l0c_slot
                        SET_FLAG('MTE2', 'MTE1', pv_mte_event)
                        WAIT_FLAG('MTE2', 'MTE1', pv_mte_event)
                        WAIT_FLAG('M', 'MTE1', 3 + mma_slot)
                        WAIT_FLAG('FIX', 'M', pv_fix_event)
                        SET_FLAG('MTE1', 'MTE2', pv_mte_event)
                        SET_FLAG('MTE1', 'M', 3 + mma_slot)
                        WAIT_FLAG('MTE1', 'M', 3 + mma_slot)
                        PIPE_BARRIER('m')
                        SET_FLAG('M', 'MTE1', 3 + mma_slot)
                        SET_FLAG('M', 'FIX', pv_fix_event)
                        WAIT_FLAG('M', 'FIX', pv_fix_event)
                        if prev_task_idx < TOTAL_UNSHARED_TASKS:
                            prev_beam_base = prev_group_base // KV_HEADS
                            prev_o_row_base = prev_beam_base * NUM_HEADS
                        SET_FLAG('FIX', 'M', pv_fix_event)
                        SET_FLAG('FIX', 'M', 2)
                        WAIT_FLAG('FIX', 'M', 2)
                        SET_FLAG('M', 'FIX', 2)
                        WAIT_FLAG('M', 'FIX', 2)
                for final_m_event in SERIAL(2):
                    WAIT_FLAG('M', 'MTE1', 3 + final_m_event)
                    WAIT_FLAG('FIX', 'M', 5 + final_m_event)
                for final_mte_event in SERIAL(2):
                    WAIT_FLAG('MTE1', 'MTE2', final_mte_event)
            with SCOPE('V'):
                for i in SERIAL(TASKS_PER_CORE):
                    side = i % TASKQUE_SLOTS
                    task_idx = unshared_cid + i * UNSHARED_CORES
                    group_base = task_idx * UNSHARED_GROUPS_PER_TASK
                    vec_group_base = group_base + vid * UNSHARED_GROUPS_PER_VEC
                    is_valid_task = task_idx < TOTAL_UNSHARED_TASKS
                    WAIT_CROSS_FLAG(UNSHARED_QK_READY_BASE + side)
                    WAIT_FLAG('v', 'mte2', 0)
                    SET_FLAG('mte2', 'v', 1)
                    WAIT_FLAG('mte2', 'v', 1)
                    if i + TASKQUE_SLOTS < TASKS_PER_CORE:
                        SET_CROSS_FLAG('V', UNSHARED_STAGE_RELEASE_BASE + side)
                    pass  # stripped: T.tile.add(unshared_s, unshared_s, unshared_mask)
                    pass  # stripped: T.tile.mul(unshared_s, unshared_s, sm_scale)
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.brcb_experiment(unshared_m_broadcast, unshared_m, UNS
                    PIPE_BARRIER('v')
                    for unshared_sub_chunk in SERIAL(KV_BATCH // UNSHARED_VECTOR_ELEMS):
                        unshared_col = unshared_sub_chunk * UNSHARED_VECTOR_ELEMS
                        pass  # stripped: T.tile.row_expand_sub_experiment(unshared_s[:, unshared_col:
                    pass  # stripped: T.tile.exp(unshared_s, unshared_s)
                    PIPE_BARRIER('v')
                    PIPE_BARRIER('v')
                    if i + 1 < TASKS_PER_CORE:
                        SET_FLAG('v', 'mte2', 0)
                    SET_FLAG('v', 'mte3', 1)
                    WAIT_FLAG('v', 'mte3', 1)
                    SET_FLAG('mte3', 'v', 0)
                    WAIT_FLAG('mte3', 'v', 0)
                    SET_FLAG('v', 'mte3', 0)
                    WAIT_FLAG('v', 'mte3', 0)
                    SET_CROSS_FLAG('MTE3', UNSHARED_SOFTMAX_READY_BASE + side)
                    if is_valid_task:
                        SET_FLAG('v', 'mte3', 1)
                        WAIT_FLAG('v', 'mte3', 1)
                        vec_beam_base = vec_group_base // KV_HEADS
                        SET_FLAG('mte3', 'v', 1)
                        WAIT_FLAG('mte3', 'v', 1)
        return
        SYNC_ALL()
        merge_worker_idx = cid * VEC_NUM + vid
        with SCOPE('V'):
            for merge_load_event in SERIAL(2):
                SET_FLAG('V', 'MTE2', merge_load_event)
            for merge_store_event in SERIAL(2):
                SET_FLAG('MTE3', 'V', 2 + merge_store_event)
            merge_worker_tile_count = (MERGE_TOTAL_TILES + MERGE_WORKERS - 1 - merge_worker_idx) // MERGE_WORKERS
            merge_worker_first_tile = merge_worker_idx
            if merge_worker_tile_count > 0:
                first_merge_row = merge_worker_first_tile * MERGE_ROW_TILE
                WAIT_FLAG('v', 'mte2', 0)
                SET_FLAG('mte2', 'v', 0)
            for merge_slot in SERIAL(MERGE_TILES_PER_WORKER):
                if merge_slot < merge_worker_tile_count:
                    merge_tile = merge_worker_first_tile + merge_slot * MERGE_WORKERS
                    merge_row = merge_tile * MERGE_ROW_TILE
                    merge_buf = merge_slot % 2
                    merge_next_buf = (merge_slot + 1) % 2
                    WAIT_FLAG('mte2', 'v', merge_buf)
                    if merge_slot + 1 < merge_worker_tile_count:
                        next_merge_row = merge_row + MERGE_WORKERS * MERGE_ROW_TILE
                        WAIT_FLAG('v', 'mte2', merge_next_buf)
                        SET_FLAG('mte2', 'v', merge_next_buf)
                    PIPE_BARRIER('v')
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.max(merge_gm, merge_s_gm, merge_u_gm[merge_buf, :, :]
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.sub(merge_cor_s, merge_s_gm, merge_gm)
                    pass  # stripped: T.tile.sub(merge_cor_u, merge_u_gm[merge_buf, :, :], merge_g
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.exp(merge_cor_s, merge_cor_s)
                    pass  # stripped: T.tile.exp(merge_cor_u, merge_cor_u)
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.mul(merge_s_gl, merge_s_gl, merge_cor_s)
                    pass  # stripped: T.tile.mul(merge_u_gl[merge_buf, :, :], merge_u_gl[merge_buf
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.add(merge_gl, merge_s_gl, merge_u_gl[merge_buf, :, :]
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.brcb_experiment(merge_s_gm_lane, merge_cor_s, MERGE_B
                    PIPE_BARRIER('v')
                    for merge_vec_chunk in SERIAL(D // MERGE_FLOAT_VECTOR_ELEMS):
                        merge_vec_col = merge_vec_chunk * MERGE_FLOAT_VECTOR_ELEMS
                        pass  # stripped: T.tile.row_expand_mul_experiment(merge_s_O[merge_buf, :, mer
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.brcb_experiment(merge_s_gl_lane, merge_cor_u, MERGE_B
                    PIPE_BARRIER('v')
                    for merge_vec_chunk in SERIAL(D // MERGE_FLOAT_VECTOR_ELEMS):
                        merge_vec_col = merge_vec_chunk * MERGE_FLOAT_VECTOR_ELEMS
                        pass  # stripped: T.tile.row_expand_mul_experiment(merge_u_O[merge_buf, :, mer
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.add(merge_s_O[merge_buf, :, :], merge_s_O[merge_buf, 
                    PIPE_BARRIER('v')
                    pass  # stripped: T.tile.brcb_experiment(merge_s_gm_lane, merge_gl, MERGE_BRCB
                    PIPE_BARRIER('v')
                    for merge_vec_chunk in SERIAL(D // MERGE_FLOAT_VECTOR_ELEMS):
                        merge_vec_col = merge_vec_chunk * MERGE_FLOAT_VECTOR_ELEMS
                        pass  # stripped: T.tile.row_expand_div_experiment(merge_s_O[merge_buf, :, mer
                    PIPE_BARRIER('v')
                    WAIT_FLAG('mte3', 'v', 2 + merge_buf)
                    PIPE_BARRIER('v')
                    SET_FLAG('v', 'mte2', merge_buf)
                    SET_FLAG('v', 'mte3', 2 + merge_buf)
                    WAIT_FLAG('v', 'mte3', 2 + merge_buf)
                    SET_FLAG('mte3', 'v', 2 + merge_buf)
            for merge_store_event in SERIAL(2):
                WAIT_FLAG('mte3', 'v', 2 + merge_store_event)
            for merge_load_event in SERIAL(2):
                WAIT_FLAG('v', 'mte2', merge_load_event)
    main(
        DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY,
        DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY,
        DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY, DUMMY,
    )  # auto-invoke to trigger flag recording
def ref_x_attention_decode(Q, K_shared, V_shared, K_unshared, V_unshared, scale, num_heads, kv_heads, decode_step, shared_block_table, shared_kv_lens, unshared_block_table, return_parts):
    Q_f = Q.float()
    K_sf = K_shared.float()
    V_sf = V_shared.float()
    if K_sf.dim() == 4:
        shared_kv_stride = K_sf.shape[1]
    else:
        shared_kv_stride = K_sf.shape[0] // REQUEST_BATCH
    if K_sf.dim() == 4:
        K_sf = K_sf.reshape(-1, K_sf.shape[-2], K_sf.shape[-1])
        V_sf = V_sf.reshape(-1, V_sf.shape[-2], V_sf.shape[-1])
    K_uf = K_unshared.float()
    V_uf = V_unshared.float()
    beam_size = Q_f.shape[0]
    group_size = num_heads // kv_heads
    decode_step = int(decode_step)
    beams_per_request = BEAMS_PER_REQUEST
    if shared_kv_lens is None:
        shared_kv_lens = 1  # placeholder (orig used stripped module)
    s_O = 1  # placeholder (orig used stripped module)
    s_O_kernel = 1  # placeholder (orig used stripped module)
    s_gm = 1  # placeholder (orig used stripped module)
    s_gl = 1  # placeholder (orig used stripped module)
    for b in range(beam_size):
        request_idx = b // beams_per_request
        shared_len = int(shared_kv_lens[request_idx].item())
        if shared_len <= 0:
            pass
        if shared_block_table is None:
            shared_token_idx = 1  # placeholder (orig used stripped module)
        else:
            block_count = (shared_len + BLOCK_N - 1) // BLOCK_N
            block_ids = shared_block_table[request_idx, :block_count].long()
            block_offsets = 1  # placeholder (orig used stripped module)
            shared_token_idx = (block_ids[:, None] * BLOCK_N + block_offsets[None, :]).reshape(-1)[:shared_len]
        for h in range(num_heads):
            kv_h = h // group_size
            K_req = K_sf[shared_token_idx, kv_h, :]
            V_req = V_sf[shared_token_idx, kv_h, :]
            scores = Q_f[b:b + 1, h, :] @ K_req.T * scale
            row_max = scores.max(dim=-1, keepdim=True).values
            scores_exp = 1  # placeholder (orig used stripped module)
            row_sum = scores_exp.sum(dim=-1, keepdim=True)
            s_O[b, h, :] = scores_exp @ V_req.float()
            s_gm[b, h, :] = row_max
            s_gl[b, h, :] = row_sum
            running_m = 1  # placeholder (orig used stripped module)
            running_l = 1  # placeholder (orig used stripped module)
            running_o = 1  # placeholder (orig used stripped module)
            for tile_start in range(0, shared_len, EFFECTIVE_BLOCK_N):
                tile_end = min(tile_start + EFFECTIVE_BLOCK_N, shared_len)
                tile_idx = shared_token_idx[tile_start:tile_end]
                tile_scores = Q_f[b:b + 1, h, :] @ K_sf[tile_idx, kv_h, :].T * scale
                tile_max = tile_scores.max(dim=-1, keepdim=True).values
                next_m = 1  # placeholder (orig used stripped module)
                old_scale = 1  # placeholder (orig used stripped module)
                tile_exp = 1  # placeholder (orig used stripped module)
                running_o = running_o * old_scale + tile_exp.to(Q.dtype).float() @ V_sf[tile_idx, kv_h, :].float()
                running_l = running_l * old_scale + tile_exp.sum(dim=-1, keepdim=True)
                running_m = next_m
            s_O_kernel[b, h, :] = running_o
    u_O = 1  # placeholder (orig used stripped module)
    u_O_kernel = 1  # placeholder (orig used stripped module)
    u_gm = 1  # placeholder (orig used stripped module)
    u_gl = 1  # placeholder (orig used stripped module)
    for b in range(beam_size):
        request_idx = b // beams_per_request
        beam_in_request = b - request_idx * beams_per_request
        physical_request_idx = request_idx
        if unshared_block_table is not None:
            physical_request_idx = int(unshared_block_table[request_idx].item())
        for h in range(num_heads):
            kv_h = h // group_size
            if K_uf.dim() == 5:
                K_req = K_uf[physical_request_idx, beam_in_request, kv_h, :decode_step, :]
                V_req = V_uf[physical_request_idx, beam_in_request, kv_h, :decode_step, :]
            else:
                K_req = K_uf[b, kv_h, :decode_step, :]
                V_req = V_uf[b, kv_h, :decode_step, :]
            scores = Q_f[b:b + 1, h, :] @ K_req.T * scale
            row_max = scores.max(dim=-1, keepdim=True).values
            scores_exp = 1  # placeholder (orig used stripped module)
            row_sum = scores_exp.sum(dim=-1, keepdim=True)
            u_O[b, h, :] = scores_exp @ V_req.float()
            u_O_kernel[b, h, :] = scores_exp.to(Q.dtype).float() @ V_req.float()
            u_gm[b, h, :] = row_max
            u_gl[b, h, :] = row_sum
    gm = 1  # placeholder (orig used stripped module)
    cor_s = 1  # placeholder (orig used stripped module)
    cor_u = 1  # placeholder (orig used stripped module)
    gl = s_gl * cor_s + u_gl * cor_u
    final_O = (s_O * cor_s + u_O * cor_u) / gl
    final_kernel = (s_O_kernel * cor_s + u_O_kernel * cor_u) / gl
    if return_parts:
        pass


TASKS_PER_CORE = 1
TOTAL_UNSHARED_TASKS = 1
PRE_LAUNCH = 0
TASKQUE_SLOTS = 1
MERGE_TOTAL_TILES = 1
MERGE_TILES_PER_WORKER = 1
xattention()
