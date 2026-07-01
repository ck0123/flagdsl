# flagdsl 设计文档

> **Status: v0.1.0 (2026-07-02)** — 实施完成。本文档前半部分（§1-§8）是设计阶段写的，
> 部分内容与实际实现有偏差。**§9 起是 v0.1.0 实际实现说明**，权威性高于前面章节。

## 9. v0.1.0 实际实现（权威）

### 9.1 核心数据结构：Event 5-tuple

```python
@dataclass
class Event:
    kind: str           # "set_flag" / "wait_flag" / "set_cross_flag" / "wait_cross_flag" / "barrier_all" / ...
    args: tuple         # 真值化的参数（pid+2 在 iter=0 求值为 int 2，iter=1 求值为 int 3）
    scope: str          # "C" / "V" / "M" / "K"（kernel-level）
    iter_ctx: tuple     # (外层循环变量, 内层循环变量, ...) — 关键设计
    line: int
```

**iter_ctx 是 v0.1.0 最关键的设计决策**。每次进入 `SERIAL(n)` 时，循环变量 push 到 `_S.iter_stack`；退出时 pop。所有 flag 事件携带当时的 iter_ctx 快照。

这让 R1/R2 能区分 5 种 ping-pong 配对模式（见 §9.3），是设计阶段没预见到、实施时发现的必要机制。

### 9.2 实际规则行为

| Rule | 设计阶段 | v0.1.0 实际 |
|------|---------|------------|
| R1 | 同 scope 内 set/wait 严格配对（流式） | 按 (scope, iter_ctx) 分桶 + 5 种 ping-pong 模式可见性（§9.3） |
| R2 | set 总数 == wait 总数 + scope 不同 | 同 + outer-set/inner-wait 模式支持（1 outer set, N inner waits） |
| R5 | 循环 eventId 复用 WARN | **No-op**（被 iter_ctx-aware R1 取代） |
| R6 | 跨 scope 时序检查 | **No-op**（DSL 顺序执行，事件流无法反映异步） |
| R7 | ping-pong prefetch 检查 | **No-op**（保留 slot 给未来 pid-aware 分析） |
| R11 | 3+ 连续 barrier_all | 3+ 连续 barrier_all 在 distinct source lines（避免循环展开误报） |
| 其他 | 与设计一致 | — |

### 9.3 R1 的 5 种 ping-pong 配对模式

实施时发现真实 tilelang 代码有 5 种合法的 set/wait 配对模式。R1 全部支持：

```
Pattern 1: 同 iter 配对
    SET(eid=N, iter=K) → WAIT(eid=N, iter=K)
    [最基本的单次配对]

Pattern 2: Outer-set/inner-wait (broadcast)
    SET(eid=N, iter=()) → WAIT(eid=N, iter=K)   [for any K]
    [循环外 set 一次, 循环里每次 iter 都 wait]

Pattern 3: Cross-iter prefetch
    SET(eid=N, iter=K) → WAIT(eid=N, iter=K+1)
    [iter N 的 set 给 iter N+1 用]

Pattern 4: Inner-set/outer-wait (post-loop drain)
    SET(eid=N, iter=K) → WAIT(eid=N, iter=())
    [循环里 set, 循环外 drain 最后一次]

Pattern 5: Cross-iter overwrite
    SET(eid=N, iter=K) 后 SET(eid=N, iter=K+m) [m > 0]
    [新 set 覆盖前一次, 前一次的 pending 自动失效]
```

R1 实现：流式扫描 + per-scope pending dict (args → list of (iter_ctx, line)) + 智能消费策略：
- wait 优先匹配 same iter_ctx 的 set
- 退化到 outer (iter_ctx=()) 的 set
- 退化到任意 earlier iter 的 set（FIFO）
- outer-set 永不 depletion（被多次 wait 消费）

### 9.4 Verifier 实际行为：表达式规范化

设计阶段说"用 ast.dump 做结构比对"——v0.1.0 实际用 `ast.unparse` + expression normalizer。

**Normalizer 处理交换律操作**（Add, Mult, BitOr, BitAnd, BitXor）：
- Flatten chained ops (`a + b + c` → sorted operand list)
- Sort operands by `ast.dump`
- 重建左结合链

所以 `pid + 2` 和 `2 + pid` 都规范化为同形式，verifier 接受。

### 9.5 Verifier 严格模式

设计阶段说"全部 flag op 严格匹配"。v0.1.0 实际：
- **严格匹配**：`set_flag`, `wait_flag`, `set_cross_flag`, `wait_cross_flag`（结构错就抓）
- **不严格**：`barrier_all`, `pipe_barrier`, `sync_all`（perf-only，手工 DSL 容易数错）

### 9.6 Skeleton Generator (设计阶段没有的工具)

实施 Task 18-19 时发现 14 个最复杂文件（22-179 flag ops）手写 DSL 不可维护。写了 `scripts/dsl_skeleton.py`：
- AST-walk 原文件，emit 可执行的 .flagdsl.py 草稿
- 处理：strip tilelang/torch/argparse 引用、递归重写 T.ceildiv/if_then_else、替换 T.<unknown> → 0
- **14 个最复杂文件全部 skeleton 直接生成、0 手工修改** 通过 check

这个工具是 v0.1.0 的关键杠杆，设计阶段没预见。

### 9.7 已验证的真实文件覆盖

设计阶段估"28 文件零误报"。v0.1.0 实际：

| 复杂度 | 文件数 | 范围 | 通过 |
|---|---|---|---|
| 简单 | 10 | 2-12 flag ops | 10/10 |
| 中等 | 10 | 12-40 flag ops | 10/10 |
| 复杂 | 5 | 22-48 flag ops | 5/5 |
| 超复杂 | 3-4 | 73-179 flag ops | 4/4 |
| **总计** | **28-29** | | **28/28** |

最大复杂度：`xattention.py`（179 flag ops + 符号 eid `SHARED_QK_READY_BASE+j`）零误报。

### 9.8 设计阶段文档（保留作历史参考）

以下章节 §1-§8 是设计阶段写的，与实际实现有偏差但保留作历史参考。读时请对照 §9 的实际说明。

---

## 1. 问题边界

### 1.1 为什么 flag 是 agent 写 NPU kernel 最容易出错的地方

观察 `code/tilelang-ascend/examples/` 下的真实代码，flag 操作的密度和复杂度远超一般 GPU kernel：

- `flash_attn_bhsd.py`：C/V 双 scope ping-pong，4 个 eventId 配对跨核通信
- `expert_chunk_gated_delta_rule.py`：单文件 35+ 处 flag 操作，`mte2/m/v/fix/mte3` 5 个 pipe 交叉配对，循环内 `pid = i % 2` 双缓冲
- `simple_fusion/matmul_add.py`：最简形态，C scope 发 `set_cross_flag("FIX", 0)`、V scope `wait_cross_flag(0)`

agent 写这种代码的失败模式：

1. **三元组错位**：`set_flag("mte2", "m", 0)` 配 `wait_flag("m", "mte2", 0)` 顺序反——直接死锁
2. **scope 错配**：C scope 里 `wait_cross_flag(0)` 但 V scope 没人 `set_cross_flag`——卡死整个核
3. **地址重叠**：`annotate_address` 把 `acc_s_ub` 和 `acc_o_ub` 都钉到 98944——数据踩踏
4. **循环 eventId 复用错序**：循环里 eventId=1 上一轮 wait 没结束这一轮就 set——异步管道乱序
5. **pipe 名字笔误**：`"mte3"` 写成 `"MTE3"`（tilelang 内部会 upper，但 triton-ascend 不会）——静默失效

这些错误有一个共同特征：**编译能过、运行挂死、报错无线索**。挂死一次整个卡就需要 reset，调试成本极高。

### 1.2 为什么需要"纯 AST"而不是跑或编译

- **跑**：需要 NPU 卡 + 完整环境 + 输入 tensor，挂死会卡住卡，agent 不可能每次提交都跑
- **编译**：tilelang 编译器本身可以做部分 sync check，但 (a) 耗时（要解析+lower+pass），(b) 报错面向编译器开发者而非 kernel 开发者，(c) 不输出"建议性"诊断
- **AST 静态分析**：毫秒级、不依赖环境、可输出针对 kernel 开发者的诊断、可在 agent 写完代码立即跑

### 1.3 80/20 定位

- **80% 通用规则**：所有 flag 代码都共享的模式（三元组匹配、scope 配对、地址不重叠、循环 set/wait 交替、eventId 唯一性）——做成规则集
- **20% 特定模式**：某些 kernel 有特殊 flag 排布（如 GDR 的 `set_flag("v","mte3",6)` + `wait_flag("v","mte3",6)` 自同步）——做成可选规则 + allowlist

## 2. AST 抽象策略

### 2.1 输入

Python 源文件，结构上识别：

- `@tilelang.jit(...)` 装饰的函数 → 一个 kernel
- 函数内的 `@T.prim_func` 内部函数 → 真正的 TIR 主体
- `with T.Kernel(...)` → kernel 主体
- `with T.Scope("C"|"V"|"M"|...)` → 同步域
- 函数内的控制流 `for / if / with` → 保留
- 函数内的 `T.xxx(...)` 调用 → 按 intrinsic 分类

### 2.2 识别方式

不用 tilelang 自己的 parser（它会触发完整 TIR 构建，重且依赖 TVM）。直接用 Python `ast` 模块解析。

```python
import ast
tree = ast.parse(source)
# 遍历树，识别 T.xxx 调用节点 ast.Call
# ast.Call.func 是 ast.Attribute，attr 是 "set_flag" 等
# 提取 args 的字面量值（pipe 名、eventId 数字）
```

限制：tilelang 的 `T.tile.add(...)`、`T.reduce_max(...)` 这种是 intrinsic，但因为我们只关心 flag/control flow，把它们当 opaque 节点跳过即可。

### 2.3 骨架 IR

把 AST 转成精简的"骨架 IR"，只保留：

```
Kernel(name, is_npu, block_dims)
└── ScopeSeq
    ├── LetStmt(name, value_expr)             # 标量赋值，如 pid = i % 2
    ├── ForLoop(var, start, stop, body)       # for k in T.serial(...)
    ├── If(cond, then, else)
    ├── WithScope(name, args)                 # with T.Scope("C") / with T.Kernel(...)
    ├── FlagOp(kind, src, dst, eventId, line) # set_flag / wait_flag / set_cross_flag / wait_cross_flag
    ├── Barrier(kind)                         # barrier_all / pipe_barrier / sync_all
    ├── AnnotateAddress(map[name→int])        # T.annotate_address
    ├── AllocBuffer(name, scope, shape, dtype)# alloc_ub/L1/L0C/L0A/L0B
    ├── Copy(src, dst)                        # T.copy (保留 dst/src 标识，剥除细节)
    └── ComputeOp(kind, args)                 # gemm_v0 / tile.add / reduce_max 等，剥到占位符
```

**关键设计：保留 `pid = i % 2` 这种标量 let**。因为 ping-pong flag 模式依赖 `pid`/`next_pid` 的循环值，要做循环展开分析必须保留标量赋值链。

### 2.4 不保留的东西

- `T.copy` 的源/目标切片表达式（保留 src/dst 名字即可，flag 分析不关心切片）
- `T.gemm_v0` 的 transpose/init 参数
- `T.tile.add/mul/sub/...` 的 dtype/broadcast 信息
- `T.reduce_*` 的 dim/clear 参数
- Tensor 的 shape/dtype（地址分析只用 buffer 名字和 alloc 顺序）

## 3. 检查规则集

规则分四层，从强到弱：

### Layer 1: 语法/契约规则（硬错必报）

- **R1 [set/wait 配对]**：每个 `wait_flag(src,dst,eid)` 在同一 scope 内必须存在前驱 `set_flag(src,dst,eid)`；每个 `set_flag` 必须有对应 wait（allowlist 例外）
- **R2 [cross_flag scope 配对]**：`set_cross_flag(pipe, eid)` 和 `wait_cross_flag(eid)` 必须 C/V 跨 scope 配对，不能同 scope
- **R3 [pipe 字面量]**：pipe 必须在 `{fix, mte1, mte2, mte3, m, v, s}` 集合内，否则报 typo 嫌疑
- **R4 [eventId 范围]**：tilelang 文档约定 eventId ∈ [0, 31]，超出报 warn

### Layer 2: 循环/顺序规则（异步管道陷阱）

- **R5 [循环 eventId 交替]**：在 `for` 循环里复用同一 eventId 时，必须严格 `set → wait → set → wait` 交替；连续两个 set 或两个 wait 报错
- **R6 [循环跨核 eventId 时序]**：跨 scope 的 `set_cross_flag(eid)` + `wait_cross_flag(eid)`，循环里 set 必须在上一轮 wait 之后
- **R7 [ping-pong 安全]**：检测 `pid = i % 2` 模式时，验证 `next_pid` 的 set 在当前 `pid` 的 wait 之前发出（异步发射前提）

### Layer 3: 地址/资源规则（数据踩踏）

- **R8 [annotate_address 不重叠]**：同一 scope（L1/L0C/UB）内所有钉死地址的 buffer，[offset, offset+size) 区间不重叠
- **R9 [annotate_address 完整]**：所有 `alloc_*` 的 buffer 要么全部被 annotate，要么全部不 annotate，混用报 warn
- **R10 [UB 容量]**：UB 总和不超过 256KB（AIV UB 限制）；L1 总和不超过 1MB

### Layer 4: 风格/可疑模式（建议性）

- **R11 [过度 barrier]**：连续 3+ 个 `barrier_all` 报 warn（可能性能问题）
- **R12 [死 wait]**：`wait_flag` 的 (src,dst,eid) 从未被 set 报 error（其实是 R1 的特例）
- **R13 [scope 嵌套]**：`with T.Scope("C")` 内部不允许再嵌 `with T.Scope("C")`（语义上 C 不可重入）

## 4. 数据流分析

### 4.1 状态

每个 scope 维护一个 flag 状态机：

```
state = {
  "set_flags": {(src,dst,eid): last_set_line},    # 已 set 但未 wait
  "cross_flags": {eid: last_set_line},             # 已 set_cross 但未 wait_cross
  "address_map": {scope: {buf_name: (offset, size)}},
}
```

### 4.2 控制流敏感分析

简单线性流不需要；但循环需要做：

- 循环第一次迭代：状态从空开始
- 循环第 N 次迭代：状态 = 上一次迭代结束状态 + 一致性约束（如 R5 的交替）
- 循环退出后：所有 set 必须有对应 wait（否则下一轮的死锁信号）

具体实现用 **abstract interpretation** 的简化版：每条语句产生状态转换函数，循环固定点迭代 2 次（足够覆盖 "set→wait→set→wait" 模式，因为 tilelang 的循环 flag 模式周期最长就是 2）。

### 4.3 跨 scope 通信

`set_cross_flag` 在 C scope，`wait_cross_flag` 在 V scope。需要：

1. 全 kernel 维护一个 `pending_cross_flags: {eid: (line, scope)}` 表
2. 进入 V scope 时，把 C scope 的 pending 表合并进来
3. wait_cross_flag 时查合并后的表

### 4.4 循环展开抽象

不展开循环，而是对 `pid = i % 2` 模式做 **symbolic constant**：

- 检测到 `pid = i % 2` → 标记 `pid ∈ {0, 1}` 循环交替
- 对涉及 `pid` 的 set_flag 参数（如 `set_flag("mte2", "v", v_flag_pid)` 其中 `v_flag_pid = pid + 2`），符号化为 `{2, 3}` 两值
- 检查 set/wait 配对时按"双值集"匹配

## 5. 实现路径

### 5.1 模块结构

```
flagdsl/
├── __init__.py
├── __main__.py              # CLI 入口
├── parser/
│   ├── ast_extractor.py     # Python ast → 骨架 IR
│   └── tilelang_intrinsics.py # intrinsic 名字识别表
├── ir/
│   ├── nodes.py             # 骨架 IR 节点定义（dataclass）
│   └── printer.py           # dump-ir 用
├── analysis/
│   ├── scope_state.py       # scope 状态机
│   ├── loop_unroll.py       # 循环 pid = i % 2 符号化
│   └── dataflow.py          # 控制流敏感分析主循环
├── rules/
│   ├── base.py              # Rule 基类：check(node, state) → Violation[]
│   ├── pairing.py           # R1, R2, R12
│   ├── literals.py          # R3, R4
│   ├── loop_order.py        # R5, R6, R7
│   ├── address.py           # R8, R9, R10
│   └── style.py             # R11, R13
├── report/
│   ├── json_reporter.py
│   └── markdown_reporter.py
└── cli.py
```

### 5.2 核心数据结构

```python
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class FlagOp:
    kind: str  # "set_flag" | "wait_flag" | "set_cross_flag" | "wait_cross_flag"
    src: Optional[str]  # pipe name, for set_flag/wait_flag
    dst: Optional[str]
    pipe: Optional[str]  # for set_cross_flag
    event_id: Optional[int | str]  # int 或符号表达式字符串（如 "pid + 2"）
    line: int
    scope: str  # "C" | "V" | "M" | "kernel"

@dataclass
class AllocBuffer:
    name: str
    scope: str  # "ub" | "L1" | "L0C" | "L0A" | "L0B"
    shape: list[int]
    dtype: str
    line: int

@dataclass
class AnnotateAddress:
    mapping: dict[str, int]  # buffer_name → offset
    line: int

@dataclass
class ScopeState:
    name: str  # "C" | "V" | ...
    set_flags: dict[tuple[str, str, str], int] = field(default_factory=dict)  # (src,dst,eid_str) → line
    cross_flags: dict[str, int] = field(default_factory=dict)  # eid_str → line
    address_map: dict[str, tuple[int, int]] = field(default_factory=dict)  # buf_name → (offset, size)
```

### 5.3 主流程

```python
def check_file(path: str, rules: list[Rule]) -> Report:
    source = Path(path).read_text()
    tree = ast.parse(source)
    kernel_nodes = ASTExtractor().extract(tree)  # list[Kernel]
    
    violations = []
    for kernel in kernel_nodes:
        # 1. 建立初始 scope 状态
        states = build_scope_states(kernel)
        # 2. 循环展开抽象（pid = i % 2 → 双值集）
        states = apply_loop_abstraction(kernel, states)
        # 3. 控制流敏感数据流分析
        for stmt in walk(kernel):
            update_states(states, stmt)
            for rule in rules:
                violations.extend(rule.check(stmt, states))
    
    return Report(violations=violations, kernel_count=len(kernel_nodes))
```

### 5.4 CLI

```bash
# 默认检查 + 报告
python -m flagdsl check <path>

# 仅 dump IR
python -m flagdsl dump-ir <path>

# 选择规则子集
python -m flagdsl check <path> --rules R1,R2,R5

# 输出格式
python -m flagdsl check <path> --format json|markdown|terminal
```

## 6. 测试策略

### 6.1 真实代码回归集

把 `code/tilelang-ascend/examples/` 下 28 个含 flag 的文件作为 ground truth（它们都是验证过可跑的），跑工具应该：

- 0 个 error（不能误报真代码）
- ≤ 10 个 warn（风格建议可放过）

任何修改后必须保持这个基线。

### 6.2 注入错误测试

对每个 ground truth 文件，构造 N 个变体，每变体注入 1 个已知错误：

- 改一个 eventId 让三元组错位
- 删一个 set_flag 让 wait 孤立
- 把 annotate_address 的 offset 改成冲突值
- 把循环里的 set/wait 顺序交换

预期：工具必须 100% 命中注入的错误，且不引入新误报。

### 6.3 agent 写的代码

phase 1 结束后，把工具接入 kernel-pilot / AscendOpGenAgent 等 agent 的输出环节，对 agent 写的 attention/gemm 代码做必跑检查，收集误报/漏报 → 迭代规则。

## 7. Roadmap

### Phase 0：设计（当前）

- 完成 README + DESIGN + RULES
- 用 28 个真实文件手工验证规则集合理性

### Phase 1：MVP（2 周）

- ast_extractor + IR 节点
- R1, R2, R3, R5（最常踩的 4 条）
- terminal + json 输出
- 真实代码回归 0 error

### Phase 2：完整规则（2 周）

- R4, R6, R7, R8, R9, R10
- 循环 pid 抽象
- markdown 报告
- 注入错误测试集

### Phase 3：生态（1 月+）

- triton-ascend gluon mbarrier 适配（独立规则集）
- 集成进 kernel-pilot / AutoTriton / AscendOpGenAgent 的 agent loop
- allowlist 机制（特定 kernel 的合法 flag 模式白名单）
- LSP 集成（写代码时实时报）

## 8. 风险与开放问题

### 8.1 循环抽象的不完备

`pid = i % 2` 是简单情形。`expert_chunk_gated_delta_rule.py` 里有 `v_flag_pid = pid + 2` 这种链式赋值，且 `pid` 在嵌套循环里被遮蔽。Phase 1 先支持单层 `i % N`，链式 let 在 Phase 2 通过 SSA 变换解决。

### 8.2 cross_flag 的 mode 参数

`set_cross_flag(pipe, flag, mode=2)` 的 mode：

- 0: 全 AIC 或全 AIV
- 1: 同 group AIV
- 2: 同 group AIC↔AIV

mode=2 是默认，多数代码省略。mode=0/1 的语义不同（跨核组），配对规则要扩展。Phase 2 处理。

### 8.3 annotate_address 的隐式 size 推断

`T.alloc_ub([block_M // 2, dim], accum_dtype)` 的 size = `block_M // 2 * dim * sizeof(accum_dtype)`，需要：

- 静态求值 `block_M = 64, dim = 512, accum_dtype = float32` → size = 32 * 512 * 4 = 65536
- 但 `block_M`、`dim` 是 kernel 参数（运行时值），需要符号化推断

Phase 1 用字面量化简（多数代码 `block_M`、`dim` 是 const），Phase 2 加上符号求值器。

### 8.4 triton-ascend 的 gluon mbarrier

triton-ascend 走 gluon 路径，用 mbarrier（CUDA 风格 barrier）而非 hardware flag。原语：`mbarrier.init / arrive / wait / expect / invalidate`。配对规则完全不同（phase-based 而非 eventId-based）。Phase 3 单独立项 `npu-ast-mbarrier-check`。

## 9. 与现有工具的关系

- **tilelang 编译器 pass**（`tilelang/transform/`）：会做 sync check 但报错面向编译器开发者，且要走到 lowering 阶段。本工具是它的前置轻量筛。
- **AscendOpGenAgent**（`code/AscendOpGenAgent/`）：agent 写完代码后可调用本工具做 preflight。
- **kernel-pilot / AutoTriton**：同上，集成进 agent loop。
- **TVM TIR well-formed check**：tilelang 内部 `check_well_formed=True` 做的检查更通用，但不针对 flag。
