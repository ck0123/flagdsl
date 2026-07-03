from v2.runtime.builtins import *
import os
import sys

pass  # stripped: torch.set_default_device('npu')
pass  # stripped: torch.manual_seed(0)
pass  # stripped: tilelang.disable_cache()
L0_MAX_SIZE = 64 * 1024
NUM_CORES = 24
pass_configs = 0  # placeholder (orig used stripped module)
def flash_attention_fwd(batch, seq_len, heads_q, heads_kv, dim, num_stages, cross_interval):
    (block_M, block_N) = (128, 128)
    dtype = 'float16'
    accum_dtype = 'float'
    sm_scale = (1.0 / dim) ** 0.5
    shape_q = [batch, heads_q, seq_len, dim]
    shape_kv = [batch, heads_kv, seq_len, dim]
    num_seq_blocks = seq_len // block_M
    block_num = num_seq_blocks * heads_q * batch
    num_iters = CEILDIV(seq_len, block_N)
    num_outer = CEILDIV(num_iters, num_stages)
    q_tasks = block_num // NUM_CORES
    r_tasks = block_num % NUM_CORES
    SEM_WS1_C2V = 0
    SEM_WS1_V2C = 1
    SEM_WS2_V2C = 2
    SEM_WS2_C2V = 3
    SEM_WS3_C2V = 4
    SEM_WS3_V2C = 5
    SIG_K_L1 = 0
    SIG_P_L1 = 1
    SIG_V_L1 = 2
    SIG_L0AB = 3
    SIG_L0C = 5
    SIG_IO_UB = 0
    SIG_S_HALF = 1
    def task_range(cid_val):
        start = cid_val * q_tasks + IF_THEN_ELSE(cid_val < r_tasks, cid_val, r_tasks)
        count = q_tasks + IF_THEN_ELSE(cid_val < r_tasks, 1, 0)
        return start, count
    def main():
        cid, vid = 0, 0
        half_M = block_M // 2
        (my_start, my_count) = task_range(cid)
        with SCOPE('C'):
            SET_CROSS_FLAG('MTE2', SEM_WS2_C2V)
            SET_FLAG('MTE1', 'MTE2', SIG_K_L1)
            SET_FLAG('MTE1', 'MTE2', SIG_P_L1)
            SET_FLAG('MTE1', 'MTE2', SIG_V_L1)
            SET_FLAG('M', 'MTE1', SIG_L0AB)
            SET_FLAG('M', 'MTE1', SIG_L0AB + 1)
            SET_FLAG('FIX', 'M', SIG_L0C)
            SET_FLAG('FIX', 'M', SIG_L0C + 1)
            for t in SERIAL(my_count):
                task_id = my_start + t
                bx = task_id % num_seq_blocks
                by = task_id // num_seq_blocks % heads_q
                bz = task_id // (num_seq_blocks * heads_q)
                kv_by = by // (heads_q // heads_kv)
                BARRIER_ALL()
                for k in SERIAL(num_outer):
                    _remaining = num_iters - k * num_stages
                    batch_iters = IF_THEN_ELSE(_remaining < num_stages, _remaining, num_stages)
                    WAIT_CROSS_FLAG(SEM_WS1_V2C)
                    for i in SERIAL(batch_iters):
                        side = i % 2
                        idx = k * num_stages + i
                        WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1)
                        SET_FLAG('MTE2', 'MTE1', SIG_K_L1)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB + side)
                        if i < 2:
                            pass
                        WAIT_FLAG('MTE2', 'MTE1', SIG_K_L1)
                        SET_FLAG('MTE1', 'MTE2', SIG_K_L1)
                        SET_FLAG('MTE1', 'M', SIG_L0AB + side)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB + side)
                        WAIT_FLAG('FIX', 'M', SIG_L0C + side)
                        SET_FLAG('M', 'MTE1', SIG_L0AB + side)
                        SET_FLAG('M', 'FIX', SIG_L0C + side)
                        WAIT_FLAG('M', 'FIX', SIG_L0C + side)
                        SET_FLAG('FIX', 'M', SIG_L0C + side)
                        if (i + 1) % cross_interval == 0 or i == batch_iters - 1:
                            SET_CROSS_FLAG('FIX', SEM_WS1_C2V)
                    WAIT_CROSS_FLAG(SEM_WS3_V2C)
                    for i in SERIAL(batch_iters):
                        side = i % 2
                        idx = k * num_stages + i
                        WAIT_FLAG('MTE1', 'MTE2', SIG_V_L1)
                        SET_FLAG('MTE2', 'MTE1', SIG_V_L1)
                        WAIT_FLAG('MTE1', 'MTE2', SIG_P_L1)
                        if i % cross_interval == 0:
                            WAIT_CROSS_FLAG(SEM_WS2_V2C)
                        SET_FLAG('MTE2', 'MTE1', SIG_P_L1)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_V_L1)
                        WAIT_FLAG('M', 'MTE1', SIG_L0AB + side)
                        SET_FLAG('MTE1', 'MTE2', SIG_V_L1)
                        WAIT_FLAG('MTE2', 'MTE1', SIG_P_L1)
                        SET_FLAG('MTE1', 'MTE2', SIG_P_L1)
                        SET_FLAG('MTE1', 'M', SIG_L0AB + side)
                        WAIT_FLAG('MTE1', 'M', SIG_L0AB + side)
                        WAIT_FLAG('FIX', 'M', SIG_L0C + side)
                        SET_FLAG('M', 'MTE1', SIG_L0AB + side)
                        SET_FLAG('M', 'FIX', SIG_L0C + side)
                        WAIT_FLAG('M', 'FIX', SIG_L0C + side)
                        SET_FLAG('FIX', 'M', SIG_L0C + side)
                        if (i + 1) % cross_interval == 0 or i == batch_iters - 1:
                            SET_CROSS_FLAG('FIX', SEM_WS3_C2V)
                    SET_CROSS_FLAG('MTE2', SEM_WS2_C2V)
            WAIT_FLAG('MTE1', 'MTE2', SIG_K_L1)
            WAIT_FLAG('MTE1', 'MTE2', SIG_P_L1)
            WAIT_FLAG('MTE1', 'MTE2', SIG_V_L1)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB)
            WAIT_FLAG('M', 'MTE1', SIG_L0AB + 1)
            WAIT_FLAG('FIX', 'M', SIG_L0C)
            WAIT_FLAG('FIX', 'M', SIG_L0C + 1)
            WAIT_CROSS_FLAG(SEM_WS1_V2C)
            WAIT_CROSS_FLAG(SEM_WS3_V2C)
        with SCOPE('V'):
            SET_CROSS_FLAG('MTE2', SEM_WS1_V2C)
            SET_CROSS_FLAG('MTE2', SEM_WS3_V2C)
            SET_FLAG('V', 'MTE2', SIG_IO_UB)
            SET_FLAG('MTE3', 'V', SIG_S_HALF)
            for t in SERIAL(my_count):
                task_id = my_start + t
                bx = task_id % num_seq_blocks
                by = task_id // num_seq_blocks % heads_q
                bz = task_id // (num_seq_blocks * heads_q)
                pass  # stripped: T.tile.fill(acc_o, 0.0)
                pass  # stripped: T.tile.fill(sumexp, 0.0)
                pass  # stripped: T.tile.fill(neg_sm, 2 ** 30)
                for k in SERIAL(num_outer):
                    _remaining = num_iters - k * num_stages
                    batch_iters = IF_THEN_ELSE(_remaining < num_stages, _remaining, num_stages)
                    WAIT_CROSS_FLAG(SEM_WS2_C2V)
                    for i in SERIAL(batch_iters):
                        cur = i % 2
                        prv = 1 - cur
                        WAIT_FLAG('V', 'MTE2', SIG_IO_UB)
                        if i % cross_interval == 0:
                            WAIT_CROSS_FLAG(SEM_WS1_C2V)
                        SET_FLAG('MTE2', 'V', SIG_IO_UB)
                        WAIT_FLAG('MTE2', 'V', SIG_IO_UB)
                        SET_FLAG('V', 'MTE2', SIG_IO_UB)
                        pass  # stripped: T.tile.mul(neg_sm[cur, :, :], neg_sm[cur, :, :], -sm_scale)
                        pass  # stripped: T.tile.min(neg_sm[cur, :, :], neg_sm[cur, :, :], neg_sm[prv,
                        pass  # stripped: T.tile.broadcast(buf_2d, neg_sm[cur, :, :])
                        pass  # stripped: T.tile.axpy(buf_2d, work_ub, sm_scale)
                        pass  # stripped: T.tile.exp(work_ub, buf_2d)
                        WAIT_FLAG('MTE3', 'V', SIG_S_HALF)
                        SET_FLAG('V', 'MTE3', SIG_S_HALF)
                        WAIT_FLAG('V', 'MTE3', SIG_S_HALF)
                        SET_FLAG('MTE3', 'V', SIG_S_HALF)
                        if (i + 1) % cross_interval == 0 or i == batch_iters - 1:
                            SET_CROSS_FLAG('MTE3', SEM_WS2_V2C)
                        pass  # stripped: T.tile.sub(r_factors[i, :, :], neg_sm[cur, :, :], neg_sm[prv
                    SET_CROSS_FLAG('MTE2', SEM_WS1_V2C)
                    for i in SERIAL(batch_iters):
                        pass  # stripped: T.tile.exp(r_factors[i, :, :], r_factors[i, :, :])
                        pass  # stripped: T.tile.mul(sumexp, sumexp, r_factors[i, :, :])
                        pass  # stripped: T.tile.add(sumexp, sumexp, sumexp_is[i, :, :])
                        pass  # stripped: T.tile.broadcast(buf_2d, r_factors[i, :, :])
                        pass  # stripped: T.tile.mul(acc_o, acc_o, buf_2d)
                        WAIT_FLAG('V', 'MTE2', SIG_IO_UB)
                        if i % cross_interval == 0:
                            WAIT_CROSS_FLAG(SEM_WS3_C2V)
                        SET_FLAG('MTE2', 'V', SIG_IO_UB)
                        WAIT_FLAG('MTE2', 'V', SIG_IO_UB)
                        SET_FLAG('V', 'MTE2', SIG_IO_UB)
                        pass  # stripped: T.tile.add(acc_o, acc_o, work_ub)
                    SET_CROSS_FLAG('MTE2', SEM_WS3_V2C)
                pass  # stripped: T.tile.broadcast(buf_2d, sumexp)
                pass  # stripped: T.tile.div(acc_o, acc_o, buf_2d)
                BARRIER_ALL()
            WAIT_FLAG('V', 'MTE2', SIG_IO_UB)
            WAIT_FLAG('MTE3', 'V', SIG_S_HALF)
            WAIT_CROSS_FLAG(SEM_WS2_C2V)
    main()  # auto-invoke to trigger flag recording


flash_attention_fwd(1, 128, 16, 1, 128, 14, 2)
