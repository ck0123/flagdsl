# 检查规则集

> **v2 当前实现（2026-07-02）**：当前重构入口是 `v2.runtime.runner.run_dsl(...)`。
> v2 使用 core-based simulator，而不是下方 v0.1.0 的扁平事件流规则体系。
> 当前活跃规则为 R2、R12、R14、R15、R16，以及 simulator 产生的 DEADLOCK。
> v0.1.0 规则说明保留在本文后半部分作为历史参考。

## v2 当前规则矩阵

| Rule | Severity | 触发条件 |
|------|----------|----------|
| R2 | ERROR | `cross_flag mode=2` set/wait 数量不符合 C->V broadcast 或 V->C collect 比例 |
| R12 | ERROR | intra `set_flag` / `wait_flag` 按 `(src,dst,eid)` 计数不匹配 |
| R14 | ERROR | 显式 C/V scope 下 intra flag 使用了另一个 core type 独占的 pipe |
| R15 | ERROR | `set_cross_flag(pipe, ...)` 的 issuing pipe 不属于当前显式 C/V scope |
| R16 | ERROR | flag 状态机出现覆盖、空 wait、iter_ctx 不匹配或完整模拟后的 pending 残留 |
| DEADLOCK | ERROR | simulator 在 stall limit 内无进展，附带等待 actor 和源码行诊断 |

实现位置：

- `v2/rules/r2_cross_flag_pair.py`
- `v2/rules/r12_intra_flag_pair.py`
- `v2/rules/r14_scope_pipe_legality.py`
- `v2/rules/r16_flag_state_iter.py`
- `v2/runtime/simulator.py`

---

> **Status: v0.1.0 (2026-07-02)** — 13 条规则中 10 条活跃，3 条 no-op（详见每条说明）。
> 每条规则的"实际行为"小节是权威说明，覆盖设计阶段的初始描述。

每条规则按以下格式描述：**语义 / 反例 / 误报边界 / 实现要点 / v0.1.0 实际行为**。

规则分层：

- **Layer 1 语法契约**：硬错必报（R1–R4）
- **Layer 2 循环顺序**：~~异步管道陷阱（R5–R7）~~ → R5/R6/R7 在 v0.1.0 全部 no-op（见各条说明）
- **Layer 3 地址资源**：数据踩踏（R8–R10）
- **Layer 4 风格可疑**：建议性（R11–R13）

---

## v0.1.0 实际规则矩阵

| Rule | 设计阶段定位 | v0.1.0 实际 | 触发条件 |
|------|------------|-----------|---------|
| R1 | ERROR 同 scope 配对 | ERROR + 5 种 ping-pong 模式 | wait 找不到匹配 set（按可见性规则） |
| R2 | ERROR 跨 scope 配对 | ERROR + outer-set/inner-wait | set/wait count 不匹配 / 同 scope 锁死 / 全空 |
| R3 | WARN pipe 字面量 | WARN + typo 建议 | pipe 不在 {fix,mte1,mte2,mte3,m,v,s} |
| R4 | WARN eventId 范围 | WARN | eventId 不在 [0, 31] |
| **R5** | WARN 循环交替 | **NO-OP** | 被 iter_ctx-aware R1 取代 |
| **R6** | ERROR 跨 scope 时序 | **NO-OP** | DSL 顺序执行无法反映异步 |
| **R7** | INFO ping-pong | **NO-OP** | 保留 slot |
| R8 | ERROR 地址重叠 | ERROR | annotate_address 区间相交 |
| R9 | WARN 混合 annotate | WARN | 同 hw scope 内部分 buffer 有 offset 部分没有 |
| R10 | WARN 容量溢出 | WARN | scope 总 bytes > 硬件容量 |
| R11 | WARN 过度 barrier | WARN（distinct source lines） | 3+ 连续 barrier_all 在不同源码行 |
| R12 | ERROR 死 wait | ERROR | wait 引用的 eventId 在整个 kernel 没人 set |
| R13 | WARN scope 嵌套 | WARN | T.Scope 在自身内重入 |

---

## Layer 1 语法契约

### R1 [set/wait 配对]

**v0.1.0 实际行为**：按 (scope, iter_ctx) 分桶 + 5 种 ping-pong 模式可见性。
- wait 优先匹配 same iter_ctx 的 set
- 退化到 outer (iter_ctx=()) 的 set（broadcast）
- 退化到任意 earlier iter 的 set（cross-iter prefetch, FIFO）
- outer-set 永不 depletion（被多次 wait 消费）
- 同 iter 内重复 set 同 args 是 bug（无 intervening wait）
- 跨 iter 同 args 新 set 覆盖旧 set 的 pending（自动失效）

详见 DESIGN.md §9.3。


**语义**：每个 `wait_flag(src, dst, eid)` 必须在同一 scope 内存在前驱 `set_flag(src, dst, eid)`；每个 `set_flag(src, dst, eid)` 必须有对应 wait（allowlist 例外）。

**反例**：

```python
# 反例 1: wait 无前驱 set
T.wait_flag("mte2", "m", 0)  # ← FAIL：scope 内无 set_flag("mte2","m",0)

# 反例 2: 三元组错位
T.set_flag("mte2", "m", 0)
T.wait_flag("m", "mte2", 0)  # ← FAIL：src/dst 顺序反

# 反例 3: 孤立 set
T.set_flag("mte2", "m", 0)   # ← FAIL：scope 内无 wait_flag("mte2","m",0)
```

**正例**：

```python
with T.Scope("C"):
    T.set_flag("mte2", "m", 0)
    # ... compute ...
    T.wait_flag("mte2", "m", 0)
```

**误报边界**：
- allowlist 中的 kernel 模式（如某些 host-driven event 不需要 wait）
- 跨 scope 的 set/wait 不算 R1 违反（属于 R2）

**实现要点**：
- 维护 `set_flags: dict[(src,dst,eid_str), line]` 状态表
- 进入新 scope 时重置表
- 遇到 wait_flag 时查表，命中后从表中删除（消费）
- scope 退出时若表非空，所有未消费的 set 报孤立

---

### R2 [cross_flag scope 配对]

**语义**：`set_cross_flag(pipe, eid)` 与 `wait_cross_flag(eid)` 必须跨 scope 配对（一个在 C，一个在 V），不能同 scope。

**反例**：

```python
# 反例 1: 同 scope 自锁
with T.Scope("C"):
    T.set_cross_flag("FIX", 0)
    T.wait_cross_flag(0)  # ← FAIL：cross_flag 不能同 scope 配对

# 反例 2: set 但无人 wait
with T.Scope("C"):
    T.set_cross_flag("FIX", 0)  # ← FAIL：V scope 中无 wait_cross_flag(0)
with T.Scope("V"):
    pass  # 没 wait

# 反例 3: wait 但无人 set
with T.Scope("C"):
    pass
with T.Scope("V"):
    T.wait_cross_flag(0)  # ← FAIL：C scope 中无 set_cross_flag(0)
```

**正例**：

```python
with T.Scope("C"):
    T.set_cross_flag("FIX", 0)      # C 发
with T.Scope("V"):
    T.wait_cross_flag(0)            # V 收
    T.set_cross_flag("MTE3", 1)     # V 发
with T.Scope("C"):
    T.wait_cross_flag(1)            # C 收
```

**误报边界**：
- 多 PE 模式下 cross_flag 可能跨 PE 而非跨 scope（Phase 2 处理）
- `set_cross_flag(pipe, eid, mode=0/1)` 的 mode 影响 scope 配对语义，mode=0 时允许同 scope（特殊）

**实现要点**：
- 全 kernel 维护 `pending_cross: dict[eid_str, (line, scope)]`
- set_cross_flag 时记入 pending
- wait_cross_flag 时查 pending，验证 scope 不同
- kernel 退出时 pending 必须为空

---

### R3 [pipe 字面量]

**语义**：`set_flag/wait_flag` 的 `src`、`dst` 参数必须在 `{fix, mte1, mte2, mte3, m, v, s}` 集合内；`set_cross_flag` 的 `pipe` 同集合。tilelang 内部会 `.upper()`，但 triton-ascend 不会，统一报 warn。

**反例**：

```python
T.set_flag("mt2", "m", 0)  # ← WARN：mt2 不在合法 pipe 集合，可能是 mte2 笔误
T.set_flag("MTE3", "v", 1) # 不报（tilelang 会 upper），但若 backend 不 upper 则 warn
```

**实现要点**：
- 大小写归一化后查表
- 笔误检测：Levenshtein 距离 1 的合法 pipe 提示 typo

---

### R4 [eventId 范围]

**语义**：tilelang/NPU 硬件约定 eventId ∈ [0, 31]（不同代略有差异，保守用 31）。超出报 warn。

**反例**：

```python
T.set_flag("mte2", "m", 100)  # ← WARN：eventId 超出硬件范围
```

**实现要点**：
- 字面量直接判断
- 符号表达式（如 `pid + 2`）求值后判断
- 不同 chip 型号范围不同，做可配置

---

## Layer 2 循环顺序

### R5 [循环 eventId 交替]

**v0.1.0 实际行为：NO-OP**。
设计阶段规划为循环 eventId 复用检测，但实施 iter_ctx 后，R1 已经能精确分析每个 iter 独立配对，R5 的"循环启发式"完全多余。保留规则 ID 占位，但不报任何违规。



**语义**：`for` 循环里复用同一 eventId 时，迭代内必须严格 `set → wait → set → wait` 交替，不能连续两个相同方向。

**反例**：

```python
for i in T.serial(N):
    T.set_flag("mte2", "m", 0)
    T.set_flag("mte2", "m", 0)  # ← FAIL：连续两个 set，第二个会覆盖前一个的状态
    T.wait_flag("mte2", "m", 0)

for i in T.serial(N):
    T.wait_flag("mte2", "m", 0)  # ← FAIL：第一个迭代就 wait，无前驱 set
    T.set_flag("mte2", "m", 0)
```

**正例**：

```python
for i in T.serial(N):
    T.set_flag("mte2", "m", 0)
    T.wait_flag("mte2", "m", 0)
    # ... compute ...
```

**误报边界**：
- 循环最后一次可能不需要 reset（特殊：如 `set_flag` 用于下一轮的 prefetch，最后一轮的 set 多余但不报）
- 双缓冲 `pid = i % 2` 的两个 eventId 分开统计（R5 只看单 eventId）

**实现要点**：
- 抽象解释：第一次迭代从空状态开始，固定点迭代 2 次
- 检测：每个 (src,dst,eid) 的访问序列在循环内必须是 `[set, wait]*` 或 `[wait, set]*`（后者需 cross scope）
- 第二次迭代退出后状态应回到空（无残留）

---

### R6 [循环跨核 eventId 时序]

**v0.1.0 实际行为：NO-OP**。
设计阶段规划为跨 scope 异步时序检查，但 DSL 是顺序执行（C scope 全部跑完再 V scope），事件流无法反映真实硬件的 C/V 并发。R2 的 count + scope-difference 检查能覆盖主要场景，R6 保留 slot 给未来 pid-aware 分析。



**语义**：跨 scope 的 `set_cross_flag(eid)` + `wait_cross_flag(eid)`，循环里 set 必须在上一轮 wait 之后。

**反例**：

```python
for k in T.serial(N):
    # C scope
    T.set_cross_flag("FIX", 0)   # 试图 set 但上一轮的 wait 还没发生
    # V scope
    T.wait_cross_flag(0)
```

第一次迭代 OK，但第二次迭代开始时 `set_cross_flag("FIX", 0)` 的状态还是上一轮的"已 set 未 wait"——会触发死锁。

**正例**（来自 flash_attn_bhsd.py）：

```python
for k in T.serial(T.ceildiv(seq_len, block_N)):
    # C scope
    T.set_cross_flag("FIX", 0)
    T.wait_cross_flag(1)  # 等 V 反向 ack
    # ...
    T.set_cross_flag("FIX", 2)
    T.wait_cross_flag(3)
# V scope
for _k in T.serial(T.ceildiv(seq_len, block_N)):
    T.wait_cross_flag(0)
    # ...
    T.set_cross_flag("MTE3", 1)
    T.wait_cross_flag(2)
    T.set_cross_flag("V", 3)
```

**实现要点**：
- 跨 scope 配对分析
- 循环跨迭代的状态迁移检查

---

### R7 [ping-pong 安全]

**v0.1.0 实际行为：NO-OP**。
设计阶段规划为 ping-pong prefetch 检查。实施 iter_ctx 后被 R1 的 5 种模式覆盖。保留 slot。



**语义**：检测 `pid = i % 2`、`next_pid = (i + 1) % 2` 模式时，验证 next_pid 的 set 在当前 pid 的 wait 之前发出（异步发射前提）。

**反例**：

```python
for i in T.serial(N):
    pid = i % 2
    next_pid = (i + 1) % 2
    
    T.wait_flag("mte2", "v", pid + 2)  # 等 pid 缓冲
    # ... compute with pid ...
    T.set_flag("mte2", "v", next_pid + 2)  # ← FAIL：next_pid 的 set 应在 wait 之前（异步发射）
```

**正例**（来自 expert_chunk_gated_delta_rule.py）：

```python
for i in T.serial(NT_i):
    pid = i % 2
    next_pid = (i + 1) % 2
    
    # 异步发射下一轮的 prefetch
    if i + 1 < NT_i:
        T.copy(..., w_chunk_l1[next_pid, :, :])
        T.set_flag("mte2", "m", next_pid)  # 立即 set next_pid
    
    # 当前轮的 wait
    T.wait_flag("mte2", "m", pid)
    # ... compute ...
```

**误报边界**：
- 不是 ping-pong 模式的循环不算（要先检测 `i % 2`）
- 最后一次迭代 `if i + 1 < N` 的条件分支 set 不算违规

**实现要点**：
- 检测 `pid = i % K` 模式（K=2 最常见，也支持 K=3/4）
- 符号化 eventId 表达式（`pid + offset`、`next_pid + offset`）
- 时序图：当前 pid 的 wait 必须在 next_pid 的 set 之后

---

## Layer 3 地址资源

### R8 [annotate_address 不重叠]

**语义**：同一 scope（L1/L0C/UB）内所有钉死地址的 buffer，`[offset, offset + size)` 区间不重叠。

**反例**（虚构，基于 flash_attn_bhsd.py 的地址表）：

```python
T.annotate_address({
    acc_o: 0,
    sumexp: 65536,
    m_i: 65664,        # ← 假设这里改成 65536，与 sumexp 重叠
    acc_s_ub: 66048,
})
# sumexp: [65536, 65536+128) = [65536, 65664)
# m_i:    [65536, 65536+128) = [65536, 65664) ← FAIL：与 sumexp 完全重叠
```

**正例**（flash_attn_bhsd.py 的实际地址）：

```python
T.annotate_address({
    acc_o: 0,           # [0, 65536)
    sumexp: 65536,      # [65536, 65664)
    m_i: 65664,         # [65664, 66048)
    acc_s_ub: 66048,    # [66048, 74240)
    m_i_prev: 74240,    # [74240, 74368)
    # ...
})
```

**实现要点**：
- 求每个 buffer 的 size：`prod(shape) * sizeof(dtype)`
- 排序后线性扫描，检查相邻区间是否重叠
- 处理"允许重叠"的别名（某些代码故意让两个 buffer 共享同一区域，需 allowlist）

---

### R9 [annotate_address 完整]

**语义**：同一 scope 内所有 `alloc_*` 的 buffer 要么全部被 annotate，要么全部不 annotate，混用报 warn。

**反例**：

```python
q_l1 = T.alloc_L1([block_M, dim], dtype)   # 未 annotate
k_l1 = T.alloc_L1([block_N, dim], dtype)
T.annotate_address({k_l1: 65536, acc_s_l1: 65536})  # ← WARN：q_l1 未 annotate
```

**实现要点**：
- 收集 scope 内所有 `alloc_*` 名字
- 与 `annotate_address` 的 key 集合对比，差集非空报 warn

---

### R10 [UB/L1 容量]

**语义**：UB 总和不超过 256KB（AIV UB 限制，因 chip 型号而异）；L1 不超过 1MB。

**反例**：

```python
# 假设多个大 buffer 累加超 256KB
acc_o = T.alloc_ub([block_M // 2, dim], "float")           # 32 * 512 * 4 = 65536 B
acc_s_ub = T.alloc_ub([block_M // 2, block_N], "float")    # 32 * 64 * 4 = 8192 B
# ... 累加超过 256 KB ← WARN
```

**实现要点**：
- 静态求 size 和
- chip 型号可配置（AIV/AIC 不同）

---

## Layer 4 风格可疑

### R11 [过度 barrier]

**语义**：连续 3+ 个 `barrier_all` 报 warn（可能性能问题或写错）。

**实现要点**：线性扫描相邻语句。

---

### R12 [死 wait]

**语义**：`wait_flag(src, dst, eid)` 的三元组从未在 kernel 内任何位置 set 报 error（R1 的特例，但更严重——可能是 wait 了别人从来不发的 flag）。

**实现要点**：kernel 全局查表，不只是 scope 内。

---

### R13 [scope 嵌套]

**语义**：`with T.Scope("C")` 内部不允许再嵌 `with T.Scope("C")`（C 不可重入，重入语义不明）。

**实现要点**：scope 栈检查。

---

## 规则启用矩阵

| Phase | 规则 | 必跑 |
|-------|------|------|
| 1 | R1, R2, R3, R5 | 是 |
| 2 | R4, R6, R7, R8, R9, R10 | 是 |
| 2 | R11, R13 | warn |
| 2 | R12 | 是 |
| 3 | 全部 + 自定义规则 | 可配置 |

## Allowlist 机制

某些 kernel 有合法但"非常规"的 flag 模式（如 host event、跨 kernel flag）。Phase 2 引入：

```yaml
# flagdsl_allowlist.yaml
- file: examples/flash_attention/flash_attn_bhsd.py
  rules: [R9]
  reason: "Q_l1 不需要 annotate，因为是 single-use buffer"
```

匹配的 violation 降级为 info，不计入 error 计数。
