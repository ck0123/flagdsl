# flagdsl v2 当前状态与设计文档

> **用途**：给下一个 agent 接手用。记录 v2 的完整设计、当前实现状态、未解决问题、下一步计划。
> **最后更新**：2026-07-02

## 0. 本次接手更新（2026-07-02）

已修复 §8 里记录的 "single VEC + vector_cores_per_aicore=2" broken 状态：

- `ArchConfig` 新增 `cube_core_units` / `vec_core_units` / `pipe_to_unit` 和 `actor_specs()`。
- `Simulator` 现在按 actor spec 创建 `CUBE.*`、`VEC0.*`、`VEC1.*` actor。
- `FlagBus` 的 intra key 已带 `(aicore_id, core_type, core_idx, src_unit, dst_unit, eid)`，VectorCore 0/1 的 intra flag 空间已隔离。
- `FlagBus` 的 cross mode=2 按 core identity 做 C→V broadcast / V→C collect。
- `runner` 的 filter 已按 C/V scope 分发；显式 `SCOPE("V")` 会复制到 2 个 VectorCore；legacy `scope="K"` 会根据 pipe 推断 C/V，但只执行一次（Vector legacy 默认 VEC0），保持旧 fixture trace 基线。
- 新增 `v2/tests/test_core_based_runner.py` 覆盖显式 V intra、C→V cross broadcast、K-scope legacy。
- 拓扑字段已改为 `vector_cores_per_aicore` / `cube_cores_per_aicore`，表达 AICore 内部 core 拓扑。
- 新增并注册 `R16_FlagStateIter`：检查 flag 状态机 set→wait、重复 set 覆盖、空 wait；tail pending 只在 simulation 完整结束时检查。
- 对照 `tilelang-ascend` 原始 a2a3 kernel 后确认：原 kernel 的 set/wait 顺序是合理的，v2 此前 false positive 的根因是 simulator 把 set 派给 src pipe actor、wait 派给 dst pipe actor 后，丢了同一个 CubeCore/VectorCore 内的源码 issue 顺序。
- `Simulator` 新增 `IssueOrderGate`：只约束同一 `(aicore_id, core_type, core_idx)` 内 flag/cross_flag 的源码 issue order；C/V core 之间仍保持并发。
- 新增并注册 `R14_IntraFlagScopeLegality` / `R15_CrossFlagPipeLegality`：检查显式 C/V scope 下 intra flag 和 cross set 的 pipe 是否属于当前 scope。legacy `scope="K"` 仍交给 runner 推断。
- 新增 `v2/tests/test_fixture_regression.py`，29 个 fixture 已固化为 pytest 参数化回归。
- 更新 README、RULES、CHANGELOG、v2/DESIGN 和 `.opencode/skills/flagdsl/SKILL.md`，把入口说明切到 v2 `run_dsl()` 和当前 core-based 规则面。
- 新增 `pytest.ini`，默认 `pytest` 只跑当前 v2 基线测试（旧 v0 tests 保留为历史文件，不再作为当前基线）。

当前验证结果：

```text
python3 -m pytest v2/tests -q
46 passed

python3 -m pytest -q
46 passed

29 fixtures:
{'OK': 29}
R2=0, R12=0, R14=0, R15=0, R16=0, DEADLOCK=0
```

之前剩余 4 个 DEADLOCK 已解决：

- `chunk_gated_delta_rule-expert_chunk_gated_delta_rule.flagdsl.py`
- `linear_attention_and_rnn-opt_gdn-opt_gdn_chunk_h.flagdsl.py`
- `linear_attention_and_rnn-opt_gdn-opt_gdn_chunk_o.flagdsl.py`
- `linear_attention_and_rnn-opt_gdn-opt_gdn_solve_tril.flagdsl.py`

下一步建议：继续做 cross_flag mode=0/1 多核语义，或者重写 fixture rewrite 工具。

## 1. v2 是什么

flagdsl v2 是 flagdsl v0.1.0 的重写。v0.1.0 用扁平事件流 + R2 计数配对，无法处理 pipeline 跨 iter 的 flag 流动。v2 用**异步并发 Unit Actor 模拟器**建模 NPU 硬件，每个 Unit（MTE2/MTE1/CUBE/FixPipe/VEC/Scalar/MTE3）是独立 asyncio actor，靠 flag_bus 协调。

**目标**：agent 写 tilelang-ascend kernel 后，flagdsl v2 静态分析 flag 流水是否正确（少 set、少 wait、iter 错位、cross-scope 路由错等）。

## 2. NPU 硬件建模（理解基础）

### 2.1 AICore / CubeCore / VectorCore 结构（关键，之前理解错的关键点）

**1 个 AICore = 1 CubeCore + 2 VectorCore**（A2/A3/A5 都是）。

- **CubeCore**：内部有 MTE2 / MTE1 / CUBE / FixPipe 等 pipe（计算单元 pipeline），以及对应的 flag 空间
- **VectorCore**：内部有 MTE2 / V / MTE3 / Scalar 等 pipe，以及对应的 flag 空间
- **2 个 VectorCore 的 flag 是完全独立的**——VectorCore 0 的 MTE2→V flag 0 和 VectorCore 1 的 MTE2→V flag 0 互不相关

**之前的错误**：把"subblock"和"VEC 计算单元/PIPE_V"混淆了。实际：
- subblock = VectorCore（硬件独立的核）
- PIPE_V / VEC 是 VectorCore **内部**的 pipe/计算单元，不是 subblock

**tilelang-ascend 的 vid**：`T.Kernel(N, is_npu=True) as (cid, vid)` 的 vid 取值 0/1，对应 2 个 VectorCore。用 `get_subblockid()` 在硬件层获取当前 VectorCore id。代码里用 vid 切数据，但 flag 操作每个 VectorCore 各执行自己的（flag 空间独立）。

### 2.2 Pipe / Unit 清单

每个 Core 内部的 pipe（计算单元 pipeline）：

**CubeCore 内部**（scope="C"）：

| Pipe | 职责 |
|---|---|
| PIPE_MTE2 | GM→L1 搬入 |
| PIPE_MTE1 | L1→L0A/L0B/BT 搬入（A5 还有 L1→UB） |
| PIPE_M (CUBE) | 矩阵乘 L0A×L0B→L0C |
| PIPE_FIX (FixPipe) | L0C→L1/GM/UB 搬出（A5 新增 L0C→UB） |

**VectorCore 内部**（scope="V"）：

| Pipe | 职责 |
|---|---|
| PIPE_MTE2 | GM→UB 搬入 |
| PIPE_V (VEC) | UB 上的 elementwise |
| PIPE_MTE3 | UB→GM 搬出（A5 还有 UB→L1） |
| PIPE_S (Scalar) | 标量运算，能和 MTE2/MTE3/V 互相 set/wait |

**注意**：PIPE_MTE2 在 CubeCore 和 VectorCore 里都有，但是**不同的物理单元**（CubeCore 的 MTE2 搬到 L1，VectorCore 的 MTE2 搬到 UB），flag 空间也独立。

### 2.3 两种 flag 同步原语

| 类型 | API | 范围 | 配对关系 |
|---|---|---|---|
| **intra flag** | `set_flag(src, dst, eid)` / `wait_flag(src, dst, eid)` | 同一个 Core 内部 pipe 之间 | **per-Core 1:1**（每个 Core 的 flag 独立） |
| **cross flag** | `set_cross_flag(pipe, eid, mode=2)` / `wait_cross_flag(eid)` | 跨 Core（CubeCore↔VectorCore，或 VectorCore↔VectorCore） | 见 §2.5 |

### 2.4 intra flag 的 per-Core 语义

`set_flag("mte2", "v", 0)` 在 VectorCore 0 里执行 → VectorCore 0 的 MTE2→V flag 0。在 VectorCore 1 里执行 → VectorCore 1 的 MTE2→V flag 0。**两个 VectorCore 的 flag 0 互不相关**。

- VectorCore 0 scope 里 `set_flag("mte2","v",0)` + `wait_flag("mte2","v",0)` → VectorCore 0 的 flag 0，1:1
- VectorCore 1 scope 里同样的代码 → VectorCore 1 的 flag 0，独立 1:1
- MTE2 物理上每个 VectorCore 各有一个（搬到自己的 UB），但**编程上每个 VectorCore 的 MTE2 flag 各有 0..7**

**intra flag 跟 1C2V 的关系**：每个 Core（CubeCore 或 VectorCore）各自 1:1，不 broadcast。但 fixture rewrite 时如果 2 个 VectorCore 各执行一次代码，filter 要把指令分给 VectorCore 0 和 VectorCore 1 各一份，各自用独立 flag 空间。

### 2.5 cross flag 的多 Core 语义

`set_cross_flag(pipe, eid, mode=2)` 的 mode=2 是"同 AICore 内 CubeCore 和 VectorCore 之间"：

- **C→V（CubeCore set）**：CubeCore `set_cross_flag(eid, mode=2)` 一次，**2 个 VectorCore 各 `wait_cross_flag(eid)` 一次**（硬件 broadcast，每个 VectorCore 各收到一份）
- **V→C（VectorCore set）**：2 个 VectorCore 各 `set_cross_flag(eid, mode=2)` 一次，**CubeCore `wait_cross_flag(eid)` 一次**（CubeCore 要收齐 2 个 VectorCore 的 set 才继续）

cross flag 是跨 Core 的，受 1C+2V 影响（broadcast / collect）。

mode=0（全核广播）和 mode=1（同组 AIV 间）v2 未实现，遇到报 UnsupportedModeError。

### 2.6 HardEvent 类型（来自 asc-devkit）

asc-devkit 的 `impl/basic_api/kernel_event.h` 定义 `HardEvent` 枚举，是 `src_dst` 形式：
- **AIC（CubeCore 侧）合法事件**：M_MTE1、MTE1_M、M_MTE2、MTE2_M、M_FIX、FIX_M、MTE2_MTE1 等（**没有 V**）
- **AIV（VectorCore 侧）合法事件**：MTE2_V、V_MTE2、MTE3_V、V_MTE3、V_V、S_V、V_S 等（**没有 M**）

**CubeCore 不能 set/wait V 相关事件，VectorCore 不能 set/wait M 相关事件**。CubeCore 和 VectorCore 之间不能直接 intra 同步，**必须走 cross_flag**。

### 2.7 数据流表（A2/A3 vs A5）

硬件数据流参考已内嵌在 `.opencode/skills/flagdsl/SKILL.md` 的 Ascend Dataflow Reference 章节。关键差异：
- A2/A3：L1↔UB 无直连，L0C→UB 无 FixPipe 直达
- A5：L1→UB 走 MTE1，L0C→UB 走 FixPipe，UB→L1 走 MTE3

### 2.2 两种 flag 同步原语

| 类型 | API | 范围 | 配对关系 |
|---|---|---|---|
| **intra flag** | `set_flag(src, dst, eid)` / `wait_flag(src, dst, eid)` | 同核内 unit 之间 | **per-unit 1:1**（见下） |
| **cross flag** | `set_cross_flag(pipe, eid, mode=2)` / `wait_cross_flag(eid)` | 跨核 CUBE↔VEC | C→V broadcast / V→C collect |

### 2.3 intra flag 的 per-unit 语义（关键，容易搞错）

**每个 unit（CUBE / VEC0 / VEC1）都有自己独立的 flag 0..7 空间**，互相无关。

`set_flag("mte2", "v", 0)` 的语义：**MTE2 完成后通知 V**。但这个 flag 是**当前执行 unit 的 MTE2 flag 0**，不是全局共享。

- VEC0 scope 里 `set_flag("mte2","v",0)` + `wait_flag("mte2","v",0)` → VEC0 的 MTE2 flag 0，set+wait 1:1
- VEC1 scope 里同样的代码 → VEC1 的 MTE2 flag 0，独立 1:1
- MTE2 物理上共享，但**编程上 CUBE MTE2 flag、VEC0 MTE2 flag、VEC1 MTE2 flag 各有 0..7**

**所以 intra flag 跟 1C2V 无关**——每个 unit 各自 1:1，不 broadcast。

### 2.4 cross flag 的多 VEC 语义

`set_cross_flag(pipe, eid, mode=2)` 的 mode=2 是"同核 AIC↔AIV"：

- **C→V（CUBE set）**：CUBE `set_cross_flag(eid, mode=2)` 一次，**2 个 VEC 各 `wait_cross_flag(eid)` 一次**（硬件 broadcast，每个 VEC 各收到一份）
- **V→C（VEC set）**：2 个 VEC 各 `set_cross_flag(eid, mode=2)` 一次，**CUBE `wait_cross_flag(eid)` 一次**（CUBE 要收齐 2 个 VEC 的 set 才继续）

cross flag 是跨 CUBE/VEC 的，受 1C2V 影响。

### 2.5 HardEvent 类型（来自 asc-devkit）

asc-devkit 的 `impl/basic_api/kernel_event.h` 定义 `HardEvent` 枚举，是 `src_dst` 形式：
- AIC（Cube 侧）合法事件：M_MTE1、MTE1_M、M_MTE2、MTE2_M、M_FIX、FIX_M、MTE2_MTE1 等（**没有 V**）
- AIV（Vector 侧）合法事件：MTE2_V、V_MTE2、MTE3_V、V_MTE3、V_V、S_V、V_S 等（**没有 M**）

**AIC 不能 set/wait V 相关事件，AIV 不能 set/wait M 相关事件**。CUBE 和 VEC 之间不能直接 intra 同步，**必须走 cross_flag**。

### 2.6 数据流表（A2/A3 vs A5）

硬件数据流参考已内嵌在 `.opencode/skills/flagdsl/SKILL.md` 的 Ascend Dataflow Reference 章节。关键差异：
- A2/A3：L1↔UB 无直连，L0C→UB 无 FixPipe 直达
- A5：L1→UB 走 MTE1，L0C→UB 走 FixPipe，UB→L1 走 MTE3

## 3. v2 当前实现

### 3.1 代码结构

```
v2/
├── DESIGN.md                  # 设计文档（初版，部分过时）
├── arch_config.json           # A2/A3 + A5 配置（Unit/路径/flag拓扑）
├── __init__.py
├── model/
│   ├── arch_config.py         # ArchConfig 加载器
│   ├── ir.py                  # Instruction / TraceEvent / Violation dataclass
│   ├── flag_bus.py            # FlagBus：intra + cross flag 路由
│   └── unit.py                # Unit Actor（asyncio）
├── runtime/
│   ├── builtins.py            # DSL builtins（SET_FLAG/SCOPE/SERIAL 等）
│   ├── runner.py              # run_dsl：exec DSL + filter + simulate + rules
│   └── simulator.py           # Simulator：asyncio.gather + 死锁检测
├── rules/
│   ├── __init__.py            # ALL_RULES 注册
│   ├── runner.py              # run_rules
│   ├── r2_cross_flag_pair.py  # R2：cross_flag set/wait count 检查
│   ├── r12_intra_flag_pair.py # R12：intra flag set/wait count 检查
│   ├── r14_scope_pipe_legality.py # R14/R15：scope/pipe 合法性检查
│   └── r16_flag_state_iter.py # R16：flag 状态机检查
└── tests/
    ├── test_smoke.py
    ├── test_core_based_runner.py
    ├── test_r16_flag_state_iter.py
    ├── test_scope_pipe_legality.py
    └── test_fixture_regression.py
```

### 3.2 执行流程

```
DSL 文件（.flagdsl.py）
    ↓ exec（v2 builtins 替换 tilelang T.*）
    ↓ _S.instructions（扁平指令流，带 iter_ctx）
    ↓ _filter_for_actor（按 CUBE.* / VEC0.* / VEC1.* actor 分发指令）
    ↓ unit_instrs = {(aicore_id, actor_name) -> [Instruction]}
    ↓ Simulator.simulate（asyncio.gather 所有 Unit actor）
    ↓ trace（按 logical_clock 排序的 TraceEvent 列表）
    ↓ run_rules（R2 等在 trace + 静态指令上检查）
    ↓ violations
```

### 3.3 关键设计决策

1. **flag_bus 的 intra key 不带 iter_ctx，但带 Core identity**：`(aicore_id, core_type, core_idx, set_unit, wait_unit, eid)`。支持 outer-set/inner-wait、cross-iter prefetch 等 ping-pong 模式，同时隔离 CubeCore / VectorCore 0 / VectorCore 1 的 flag 空间。iter_ctx 只记 trace。
2. **set_flag 后 `await asyncio.sleep(0)`**：让生产者 set 后 yield，避免 back-to-back set 塌缩（生产者两次 set 同一 ev，第一次被 wait clear 后第二次 set 已跑完，第二个 wait 等不到）。
3. **同 Core issue-order gate**：同一 CubeCore/VectorCore 内的 flag/cross_flag 按源码 issue 顺序执行，避免 pipe actor 越过源码中的 wait 产生假覆盖；不同 C/V core 之间仍并发。
4. **死锁检测**：watchdog 协程，logical_clock 在 stall_limit=500 步内没推进就 raise DeadlockError，附带 per-actor 诊断（哪个 unit 卡在哪行、等谁、set_unit 有没有 matching set）。
5. **死锁时也跑规则**：runner 捕获 DeadlockError，用 partial trace + 静态指令跑 R2/R12/R14/R15/R16，把 DeadlockError 转成 DEADLOCK Violation。
6. **placeholder 代入**：DSL 里 `SERIAL(n)` 的 n 是符号，exec 时用 arch_config.placeholders 代入（M=128, K=512 等）。

### 3.4 cross flag 多 VectorCore 实现（已完成）

flag_bus 的 `set_cross_flag` / `wait_cross_flag` 区分 C→V 和 V→C：

- **C→V（set_unit=CUBE）**：CubeCore set 一次，flag_bus 用 `(eid, aicore_id, "CUBE", 0)` 一个 ev。每个 VectorCore 的 wait 各自消费 broadcast copy。
- **V→C（set_unit=VECx）**：每个 VectorCore set 自己的 ev `(eid, aicore_id, "VEC", vec_idx)`。CubeCore wait 扫描所有 VectorCore set ev，等齐 `vector_core_count` 个才返回，然后 clear 所有。

pending wait 机制：wait 先到、set 后到时，wait 创建 `(eid, core, "(pending-c2v)")` 或 `(eid, core, "(pending-v2c)")` 占位 ev，set 到了唤醒它。

### 3.5 R2 规则（cross_flag count 检查，已完成）

R2 在**静态指令流**（不是 trace，因为死锁时 trace 不完整）上检查 cross_flag set/wait count：

- C→V（set 在 C scope，wait 在 V scope）：`set_count × vector_cores_per_aicore == wait_count`
- V→C（set 在 V scope，wait 在 C scope）：`set_count == wait_count × vector_cores_per_aicore`
- 其他（同 scope/mixed）：严格 1:1

### 3.6 死锁诊断（已完成）

DeadlockError 报错时附带每个 waiting actor 的：
- 卡在哪行、什么指令
- wait_flag：等谁的 set，flag 当前状态，set_unit 的指令流有没有 matching set
- wait_cross_flag：互补 unit 是谁，它的指令流有没有 matching set

## 4. 当前测试结果（29 个 fixture）

```
Summary: 29 OK, 0 R2-FAIL, 0 R12-FAIL, 0 R16-FAIL, 0 DEADLOCK
```

### 4.1 29 OK（含修过的）

- causal_conv1d（trace=28）
- dispatch_combine_shmem（trace=2）
- flash_attn_bhsd（trace=0，无 flag）
- HISA* ×2（trace=0）
- lightning_indexer* ×2（trace=3）
- gdn_chunk_o（trace=9）
- gdn_chunk_scaled_dot_kkt（trace=3）
- gdn_wy_fast（trace=3）
- linear_attention_causal（trace=27）
- linear_attention_normalize（trace=3）
- opt_gdn_chunk_cumsum（trace=8）
- opt_gdn_chunk_h（trace=104，IssueOrderGate 修复后 OK）
- opt_gdn_chunk_o（trace=37，IssueOrderGate 修复后 OK）
- opt_gdn_chunk_scaled_dot_kkt（trace=13，**已修 fixture**）
- opt_gdn_solve_tril（trace=85，IssueOrderGate 修复后 OK）
- opt_gdn_wy_fast（trace=16）
- chunk_gated_delta_rule（trace=98，IssueOrderGate 修复后 OK）
- moe_token_permute* ×2
- simple_fusion-matmul_add* ×2
- sparse_flash_attn_pa* ×2（trace=0）
- sparse_flash_attn_gqa（trace=18）
- sparse_flash_attn_mask* ×2（trace=960）
- xattention（trace=0）

### 4.2 之前 4 个 DEADLOCK（已解决）

| fixture | 卡住位置 | 推测原因 |
|---|---|---|
| chunk_gated_delta_rule | CUBE wait_flag(mte2→m, eid=4) | 复杂 intra+cross 交错 |
| opt_gdn_chunk_h | MTE2 wait_flag(v→mte2, eid=0, iter=(1,)) | iter 错位 |
| opt_gdn_chunk_o | VEC0 wait_flag(mte2→v, eid=0) | intra flag 多 VEC 共享 ev（见 §5） |
| opt_gdn_solve_tril | MTE2 wait_flag(fix→mte2, eid=0) | FixPipe 没 set |

实际根因不是原始 tilelang kernel 错误，而是 v2 simulator 缺少同一 core 内源码 issue 顺序约束。`IssueOrderGate` 修复后 4 个 fixture 均 OK。

### 4.3 已修的 2 个 fixture

- `opt_gdn_chunk_o`：V scope 的 `wait_cross_flag` 错误地包进循环（rewrite bug），移出循环后 OK→deadlock（暴露更深问题）
- `opt_gdn_chunk_scaled_dot_kkt`：同上，修后 OK

## 5. v2 建模与真实硬件的差异（核心待解决）

### 5.1 真实硬件模型（已确认）

- **1 AICore = 1 CubeCore + 2 VectorCore**
- 每个 Core（CubeCore 或 VectorCore）内部有独立的 pipe（MTE2/MTE1/M/FIX 或 MTE2/V/MTE3/S）和**独立的 flag 空间**
- intra flag 是 per-Core 的：VectorCore 0 的 MTE2→V flag 0 跟 VectorCore 1 的无关
- cross flag 是跨 Core 的：CubeCore↔VectorCore，受 1C2V 影响（C→V broadcast，V→C collect）

### 5.2 旧建模问题（已修复）

此前 v2 的 arch_config 把 unit 平铺成一个 list（MTE2/MTE1/CUBE/FixPipe/VEC/Scalar/MTE3），不区分 CubeCore 和 VectorCore 的归属。这导致：

1. **intra flag 的 key 不带 Core 归属**：`(core_id, set_unit, wait_unit, eid)`。VectorCore 0 的 MTE2→V flag 和 VectorCore 1 的用同一个 ev，互相干扰。已改为 `(aicore_id, core_type, core_idx, set_unit, wait_unit, eid)`。
2. **PIPE_MTE2 歧义**：CubeCore 的 MTE2（GM→L1）和 VectorCore 的 MTE2（GM→UB）在 arch_config 里都叫 "MTE2"，但实际是不同物理单元，flag 空间独立。
3. **single VEC + vector_cores_per_aicore=2 不一致**：之前实现把 VEC 拆成 VEC0/VEC1 两个 actor，但又改回单 VEC，导致 R2 误报和 V→C collect 死锁。已改成 core-based actor specs。

### 5.3 当前 Core-based 建模方案

**arch_config 已改为 Core-based**：

```json
{
  "a2a3": {
    "core_config": {"cube_cores": 1, "vec_cores": 2},
    "cube_core_units": ["MTE2", "MTE1", "CUBE", "FixPipe"],
    "vec_core_units": ["MTE2", "VEC", "MTE3", "Scalar"],
    "pipe_to_unit": {"mte2": "MTE2", "m": "CUBE", "fix": "FixPipe", "v": "VEC", "mte3": "MTE3", "s": "Scalar"}
  }
}
```

每个 AICore 创建 core-local pipe actors，例如 `CUBE.MTE2`、`CUBE.CUBE`、`VEC0.MTE2`、`VEC0.VEC`、`VEC1.MTE2`、`VEC1.VEC`。actor 带 `(aicore_id, core_type, core_idx)`，FlagBus 用这个 identity 隔离每个 Core 的 flag 空间。

**flag_bus 改动**：

- intra flag key 加 core_type + core_idx：`(aicore_id, core_type, core_idx, set_pipe, wait_pipe, eid)`
  - core_type = "CUBE" 或 "VEC"
  - core_idx = 0（CubeCore 只有一个，idx=0；VectorCore 0/1，idx=0/1）
- cross flag key 加 aicore_id：`(eid, aicore_id, set_core_type, set_core_idx)`
  - C→V：set_core_type="CUBE", core_idx=0；wait 在 2 个 VectorCore 各消费一次（broadcast）
  - V→C：2 个 VectorCore 各 set 一次；CubeCore wait 收齐 2 个

**Unit actor 改动（已完成）**：

每个 actor 知道自己的 `(aicore_id, core_type, core_idx)`。调用 flag_bus 时传这些参数。

**filter 改动（已完成）**：

- C scope 的指令 → CubeCore actor（core_type="CUBE", core_idx=0）
- V scope 的指令 → 2 个 VectorCore actor 各一份（core_type="VEC", core_idx=0 和 1）
- intra flag 在 V scope：每个 VectorCore 各执行自己的 set+wait，用各自的 flag 空间（key 不同，互不干扰）
- legacy `scope="K"`：根据 pipe 推断 C/V，但只执行一次（Vector legacy 默认 VEC0），保持旧 fixture trace 基线。

### 5.4 R2 规则的修正

R2 的 cross_flag count 检查要按 Core-based 语义：
- C→V：1 set × `vector_cores_per_aicore` == wait_count
- V→C：set_count == wait_count × `vector_cores_per_aicore`
- intra flag：每个 Core 各 1:1（不 broadcast）

### 5.5 当前效果

- R2 多 VEC 误报已清零。
- 当前 fixture 汇总为 29 OK，并已固化为 pytest 参数化回归。
- 不引入 intra broadcast（保持 per-Core 1:1）。

## 6. 其他 TODO

### 6.1 scope/pipe 合法性检查（R14/R15，已完成）

C scope 不能 set/wait V 相关事件（AIC 限制），V scope 不能 set/wait M/FIX/MTE1 等 CubeCore-only 事件。`v2/rules/r14_scope_pipe_legality.py` 已实现：

- R14：检查 `set_flag` / `wait_flag` 的 src/dst pipe 是否属于显式 C/V scope。
- R15：检查 `set_cross_flag(pipe, ...)` 的 issuing pipe 是否属于显式 C/V scope。`SET_CROSS_FLAG("V", ...)` 在 V scope 合法，因为 tilelang-ascend 允许由 PIPE_V 发起 cross event。

当前 29 个 fixture 不触发 R14/R15。

### 6.2 intra flag count 检查（R12，已完成）

`v2/rules/r12_intra_flag_pair.py` 已实现 intra flag set/wait count 检查。当前 29 个 fixture 不触发 R12。

### 6.3 iter/state 检查（R16，已完成）

`v2/rules/r16_flag_state_iter.py` 已实现。它能抓同一个 `(src,dst,eid)` 在 wait 消费前再次 set 的覆盖问题，也检查 set/wait 的 iter_ctx 是否符合保守合法关系（同 iter、prefix、同层相邻迭代）。IssueOrderGate 修复后当前 29 个 fixture 不触发 R16。

### 6.4 多核支持

当前 num_cores 默认 1。cross_flag mode=0（全核广播）和 mode=1（同组 AIV 间）未实现，遇到直接 raise UnsupportedModeError。

### 6.5 fixture rewrite 工具

v0.1.0 有 `scripts/dsl_skeleton.py` 从原 tilelang 文件生成 DSL 草稿。v2 删了 scripts/，后续要重写。当前 fixture 是手写/旧工具生成的，有些有 rewrite bug（如把不循环的 cross_flag 包进循环）。

### 6.6 回归测试

29 OK 的 fixture summary 已做成 pytest 回归测试：`v2/tests/test_fixture_regression.py` 参数化跑全部 `.flagdsl.py`，断言所有 actor 完成且无 violation。

## 7. 已知 fixture rewrite bug

对比原始 tilelang-ascend 代码，发现 fixture rewrite 的问题：

1. **`opt_gdn_chunk_o`**：V scope 的 `wait_cross_flag(0)` / `wait_cross_flag(2)` 原本不在循环里，fixture 错误地包进 `for i in SERIAL(bv_num):` 循环。已修。
2. **`opt_gdn_chunk_scaled_dot_kkt`**：V scope 的所有 flag op 原本不在循环里，fixture 错误包进循环。已修。
3. **4 个 deadlock fixture**：可能也有类似 rewrite bug，但还没逐个对比。`chunk_gated_delta_rule` 原始代码有 vid 切分但 fixture strip 了，intra flag 链可能漏了。

## 8. 下一步计划（按优先级）

### 当前阶段：不依赖 Core-based 重构的规则完善

#### Phase A: R12 intra flag count 检查（已完成 ✅）
- 实现了 `v2/rules/r12_intra_flag_pair.py`，检查 intra flag 的 set/wait count（per-(src,dst,eid) 1:1）
- R12 用**原始指令流**（pre-filter），不是 flat_instrs——因为 filter 把 set 分给 src unit、wait 分给 dst unit，会 split count
- runner.py 同时传 `instructions`（原始）和 `flat_instructions`（filter 后），规则自己选
- 当前 0 个 fixture 触发 R12（没有 intra flag count 不匹配的真 bug）——但 Core-based 重构后多 VEC intra flag 可能暴露
- 工作量：~60 行

#### Phase B: R16 state 检查（已完成 ✅）
- 实现了 `v2/rules/r16_flag_state_iter.py`
- 检查 intra flag 和 cross_flag 的状态演化：set 覆盖、wait 空读
- tail pending 只在 simulator 完整结束时检查，避免 deadlock partial trace 误报
- 新增 `v2/tests/test_r16_flag_state_iter.py`

#### Phase C: 回归测试（已完成 ✅）
- 新增 `v2/tests/test_fixture_regression.py`
- 把 29 个 fixture 做成 pytest 参数化回归，断言 `all(actor.done)` 且 `violations == []`

#### Phase E: scope/pipe 合法性规则（已完成 ✅）
- 新增 `v2/rules/r14_scope_pipe_legality.py`
- R14 检查显式 C/V scope 下 intra flag 的 src/dst pipe 归属
- R15 检查显式 C/V scope 下 cross set issuing pipe 归属
- 新增 `v2/tests/test_scope_pipe_legality.py`

#### Phase D: Issue-order gate（已完成 ✅）
- 对照 `tilelang-ascend/examples/...` 原始 kernel，确认源码中 set/wait 顺序合法
- `Simulator` 新增 `IssueOrderGate`，按 `(aicore_id, core_type, core_idx)` 约束 flag/cross_flag 的源码 issue 顺序
- 新增回归测试 `test_source_issue_order_blocks_producer_runahead`
- 当前 29 fixture 全部 OK

#### Core-based baseline repair（已完成 ✅）
- arch_config.json 已加入 Core-based 结构（cube_core_units / vec_core_units / pipe_to_unit）
- flag_bus intra key 已加 (core_type, core_idx)
- flag_bus cross flag 已区分 C→V broadcast / V→C collect，按 `vector_cores_per_aicore`
- Unit actor 已带 (aicore_id, core_type, core_idx)
- filter 已把 C scope 指令给 CubeCore，V scope 指令给 2 个 VectorCore 各一份
- 新增 `v2/tests/test_core_based_runner.py`

### 其他 TODO（§6）
- §6.4 多核支持（mode=0/1 cross_flag）
- §6.5 fixture rewrite 工具（重写 dsl_skeleton.py）

## 9. 关键文件位置

- v2 代码：`/Users/qiaolina/Code/oh-my-knowledge/code/flagdsl/v2/`
- fixture：`/Users/qiaolina/Code/oh-my-knowledge/code/flagdsl/tests/fixtures/dsl/`（29 个 .flagdsl.py）
- 原始 tilelang-ascend：`/Users/qiaolina/Code/oh-my-knowledge/code/tilelang-ascend/examples/`
- asc-devkit 硬件文档：`/Users/qiaolina/Code/oh-my-knowledge/code/asc-devkit/`
- 硬件数据流参考：已内嵌在 `/Users/qiaolina/Code/oh-my-knowledge/code/flagdsl/.opencode/skills/flagdsl/SKILL.md`
- agent skill：`/Users/qiaolina/Code/oh-my-knowledge/code/flagdsl/.opencode/skills/flagdsl/SKILL.md`

## 10. 跑测试的命令

```bash
cd /Users/qiaolina/Code/oh-my-knowledge/code/flagdsl
python3 -c "
import sys; sys.path.insert(0, '.')
from v2.runtime.runner import run_dsl
trace, sim, vs = run_dsl('tests/fixtures/dsl/<fixture>.flagdsl.py', stall_limit=300, wait_timeout=0.5)
print(f'trace={len(trace)}, done={all(a.done.is_set() for a in sim.actors)}')
for v in vs: print(v)
"
```

跑全部 29 个：
```bash
python3 -c "
import sys; sys.path.insert(0, '.')
from v2.runtime.runner import run_dsl
import os
fixtures = sorted(f for f in os.listdir('tests/fixtures/dsl') if f.endswith('.flagdsl.py'))
for f in fixtures:
    try:
        trace, sim, vs = run_dsl(f'tests/fixtures/dsl/{f}', stall_limit=300, wait_timeout=0.5)
        done = all(a.done.is_set() for a in sim.actors)
        r2 = [v for v in vs if v.rule_id == 'R2']
        r12 = [v for v in vs if v.rule_id == 'R12']
        r16 = [v for v in vs if v.rule_id == 'R16']
        dead = [v for v in vs if v.rule_id == 'DEADLOCK']
        status = 'OK' if done and not r2 and not r12 and not r16 and not dead else 'FAIL'
        print(f'{status:8} {f}: trace={len(trace)}')
    except Exception as e:
        print(f'ERROR    {f}: {e}')
"
```
