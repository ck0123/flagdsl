# flagdsl v2 设计文档

> **Status: 当前实现基线 (2026-07-02)** — v2 已从草案推进到 core-based
> simulator：1 AICore = 1 CubeCore + 2 VectorCore，intra flag 按 core
> identity 隔离，cross_flag mode=2 支持 C->V broadcast / V->C collect。
> 当前验证：`python3 -m pytest v2/tests -q` -> 46 passed，29 fixture
> regression 全部无 violation。

本文件保留 v2 的设计动机和实现结构。最新交接状态见
`docs/v2/CURRENT-STATE.md`。

## 0. 为什么推倒重来

### v0.1.0 的根本缺陷

1. **事件流扁平化**：`_S.events` 是按代码文本顺序排的扁平 list，C scope 全跑完再跑 V scope。但真实硬件 C 和 V 是并发的，事件流顺序 ≠ 硬件执行顺序。
2. **iter_ctx 是快照不是状态**：每次 `_record()` 时 push 当前循环变量到 `iter_ctx`，但 cross_flag 的 eid 是**跨 iter 流动的硬件信号**——set 在 iter=0，wait 可能要等 iter=2 才消费。v0.1.0 把它们当成两条独立事件，靠 R2 数 set/wait count 配对，丢失了 eid 状态机的演化。
3. **R6 no-op**：跨 scope 时序检查在 v0.1.0 直接放弃，理由是"DSL 事件流顺序无法反映异步"。但真实硬件就是异步的，flagdsl 不建模异步就抓不到 pipeline bug。
4. **placeholder 代入 + R16 数值配对也救不了**：即使代入 K=512 → n=4 真跑 4 轮，按 `(flag, iter_ctx)` 配对仍然错——pipeline 中 eid 会被复用，iter=2 的 `wait_cross_flag(0)` 不能配 iter=0 的 `set_cross_flag(0)`（那个早被 iter=0 的 wait 消费了），要配 iter=2 的 set。

### 必须建模的东西

| 概念 | 为什么必须 |
|---|---|
| **C/V 并发执行** | C scope 和 V scope 同时跑，cross_flag 是它们之间的 happens-before 边 |
| **eid 状态机** | 每个 eid 有 EMPTY/PENDING 状态，set→PENDING，wait→EMPTY，跨 iter 演化 |
| **Unit Actor** | NPU 真实设计就是 MTE2/MTE1/CUBE/FixPipe/VEC/MTE3 各自独立轮询，靠 flag 协调 |
| **placeholder 代入** | DSL 里 `SERIAL(n)` 的 n 是符号，必须代入数值才能真正跑循环展开 |

### 不建模的东西

| 概念 | 为什么不 |
|---|---|
| **Buffer 当前内容** | flagdsl 不管数据正确性，只管 flag 流水自洽 |
| **数据依赖推导** | agent 自己负责在 data_op 前写 wait_flag，flagdsl 不自动推导"该 wait 谁" |
| **真实性能延迟** | 只建模 happens-before，不量化 cycle 数 |
| **mode=0/1 cross_flag** | Attention 主要用 mode=2，其他直接 unsupported 报 WARN |

## 1. 系统分层

```
┌──────────────────────────────────────────────────────────────┐
│  Layer 4: 规则检查器                                          │
│  在 trace + static instructions 上跑 R2/R12/R14/R15/R16       │
└──────────────────────────┬───────────────────────────────────┘
                           │ consume
┌──────────────────────────┴───────────────────────────────────┐
│  Layer 3: Trace                                               │
│  按 logical_clock 排序的 flag 事件流                          │
│  每条: (aicore_id, actor/unit, iter, kind, args, clock)       │
└──────────────────────────┬───────────────────────────────────┘
                           │ produced by
┌──────────────────────────┴───────────────────────────────────┐
│  Layer 2: Runtime — Unit Actor 模拟器（asyncio）              │
│                                                               │
│  ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐     │
│  │ MTE2   │ │ MTE1   │ │ CUBE   │ │FixPipe │ │ MTE3   │     │
│  │ actor  │ │ actor  │ │ actor  │ │ actor  │ │ actor  │     │
│  └───┬────┘ └───┬────┘ └───┬────┘ └───┬────┘ └───┬────┘     │
│      │          │          │          │          │            │
│      ▼          ▼          ▼          ▼          ▼            │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │  FlagBus（asyncio.Event 字典）                           │ │
│  │  - 核内: (aicore, core_type, core_idx, src, dst, eid)    │ │
│  │  - 核间 mode=2: C->V broadcast / V->C collect            │ │
│  └──────────────────────────────────────────────────────────┘ │
└──────────────────────────┬───────────────────────────────────┘
                           │ drives
┌──────────────────────────┴───────────────────────────────────┐
│  Layer 1: Modeling                                            │
│  - arch_config.json (Unit 清单 + 路径表，NO Buffer)           │
│  - Unit 自带指令过滤器                                        │
└────────────────────────────────────────────────────────────────┘
```

## 2. Layer 1: Modeling

### 2.1 arch_config.json

```json
{
  "default_arch": "a2a3",
  "arches": {
    "a2a3": {
      "name": "A2/A3 (Atlas 910B/310P, NPU_ARCH 2201/3100)",
      "core_config": {"cube_cores_per_aicore": 1, "vector_cores_per_aicore": 2},
      "cube_core_units": ["MTE2", "MTE1", "CUBE", "FixPipe"],
      "vec_core_units": ["MTE2", "VEC", "MTE3", "Scalar"],
      "pipe_to_unit": {
        "mte2": "MTE2", "mte1": "MTE1", "m": "CUBE",
        "fix": "FixPipe", "v": "VEC", "mte3": "MTE3", "s": "Scalar"
      },
      "units": [
        {"name": "MTE2",    "paths": ["GM->L1", "GM->UB"]},
        {"name": "MTE1",    "paths": ["L1->L0AB", "L1->BT"]},
        {"name": "CUBE",    "paths": ["L0AB->L0C", "L0AB+BT->L0C"]},
        {"name": "FixPipe", "paths": ["L0C->L1", "L0C->GM"]},
        {"name": "VEC",     "paths": ["UB->UB"]},
        {"name": "Scalar",  "paths": []},
        {"name": "MTE3",    "paths": ["UB->GM", "L1->GM"]}
      ],
      "c_to_v_pipes": ["fix"],
      "v_to_c_pipes": ["mte3"]
    },
    "a5": {
      "name": "A5 (Atlas 950PR/DT, NPU_ARCH 5102)",
      "core_config": {"cube_cores_per_aicore": 1, "vector_cores_per_aicore": 2},
      "units": [
        {"name": "MTE2",    "paths": ["GM->L1", "GM->UB"]},
        {"name": "MTE1",    "paths": ["L1->L0AB", "L1->BT", "L1->UB"]},
        {"name": "CUBE",    "paths": ["L0AB->L0C", "L0AB+BT->L0C"]},
        {"name": "FixPipe", "paths": ["L0C->UB", "L0C->L1", "L0C->GM"]},
        {"name": "VEC",     "paths": ["UB->UB"]},
        {"name": "Scalar",  "paths": []},
        {"name": "MTE3",    "paths": ["UB->GM", "UB->L1", "L1->GM"]}
      ],
      "c_to_v_pipes": ["fix", "mte1"],
      "v_to_c_pipes": ["mte3"]
    }
  },
  "placeholders": {"M": 128, "N": 128, "K": 512, "K_loop": 4, "Q_seq": 128, "KV_seq": 512}
}
```

### 2.2 Unit 清单

每个 concrete actor 是一个 core-local pipe，**有自己的一份指令流**
（静态筛好的 list）+ pc。Actor 由 `ArchConfig.actor_specs()` 生成。

CubeCore actor：
- `CUBE.MTE2`
- `CUBE.MTE1`
- `CUBE.CUBE`
- `CUBE.FixPipe`

VectorCore actor：
- `VEC0.MTE2` / `VEC1.MTE2`
- `VEC0.VEC` / `VEC1.VEC`
- `VEC0.MTE3` / `VEC1.MTE3`
- `VEC0.Scalar` / `VEC1.Scalar`

### 2.3 指令过滤器

DSL 解析后得到扁平指令流。每个 Unit 静态筛出"我的"指令：

| 指令类型 | 归属规则 |
|---|---|
| `T.copy(A, B)` | 查 arch_config 的 paths，from A to B 的搬运单元是谁 |
| `T.gemm(...)` | CUBE |
| `T.reduce_sum(...)` 等 elementwise | VEC |
| `set_flag(src, dst, eid)` | set 端 = src |
| `wait_flag(src, dst, eid)` | wait 端 = dst |
| `set_cross_flag(pipe, eid, mode=2)` | C scope → `CUBE.CUBE`；V scope → `VEC0.VEC` + `VEC1.VEC` |
| `wait_cross_flag(eid)` | C scope → `CUBE.CUBE`；V scope → `VEC0.VEC` + `VEC1.VEC` |
| `barrier_all()` | 所有 Unit 都要执行 |

## 3. Layer 2: Runtime

### 3.1 Unit Actor 基类（当前实现要点）

```python
class Unit:
    name: str
    core_id: int
    core_type: str       # "CUBE" / "VEC"
    core_idx: int        # CubeCore=0, VectorCore=0/1
    actor_name: str      # "CUBE.MTE2" / "VEC0.VEC" / ...
    arch: ArchConfig
    instructions: list
    pc: int = 0
    flag_bus: FlagBus
    trace: list
    issue_gate: IssueOrderGate

    async def run(self):
        while self.pc < len(self.instructions):
            instr = self.instructions[self.pc]
            await self.issue_gate.wait_turn(self, instr)
            try:
                await self.execute(instr)
            finally:
                self.issue_gate.finish_turn(self, instr)
            self.pc += 1

    async def execute(self, instr):
        # set_flag/wait_flag call FlagBus with
        # (aicore_id, core_type, core_idx, set_unit, wait_unit, eid).
        # cross_flag mode=2 uses C->V broadcast or V->C collect.
        ...
```

### 3.2 FlagBus

```python
class FlagBus:
    """核内 flag + 核间 cross_flag 的统一投递系统"""

    # 核内: (aicore_id, core_type, core_idx, set_unit, wait_unit, eid)
    intra_flags: dict

    # 核间 mode=2:
    #   C->V broadcast: CubeCore set once, each VectorCore consumes a copy
    #   V->C collect: each VectorCore sets once, CubeCore waits for all
    cross_mode2: dict
```

### 3.3 死锁检测

asyncio 模拟如果所有 actor 都在 wait 没人 set → 死锁。用 watchdog coroutine 检测：

```python
async def deadlock_watchdog(simulator, timeout=1000):
    """如果 logical_clock 在 timeout 步内没推进，判定死锁"""
    last_clock = simulator.logical_clock
    for _ in range(timeout):
        await asyncio.sleep(0)
        if simulator.logical_clock > last_clock:
            return  # 有进展
        last_clock = simulator.logical_clock
    raise DeadlockError(f"no progress in {timeout} steps; "
                        f"waiting actors: {simulator.waiting_actors()}")
```

### 3.4 placeholder 代入

DSL 里 `SERIAL(n)` 的 n 是符号，exec 时注入 placeholder：

```python
def run_dsl(dsl_path, arch, num_cores=1, placeholders=None):
    placeholders = placeholders or arch.default_placeholders
    src = Path(dsl_path).read_text()
    # exec 时 globals 注入 placeholder，所以 SERIAL(n) 中 n 已被代入成 int
    globals_dict = {"__name__": "__main__", **BUILTINS, **placeholders}
    exec(compile(src, dsl_path, "exec"), globals_dict)
```

### 3.5 simulator 主流程

`run_dsl()` 的当前流程：

1. `exec` `.flagdsl.py`，v2 builtins 记录原始 `Instruction` 列表。
2. 按 `arch.actor_specs()` 和 C/V scope 过滤到 concrete actor。
3. `Simulator` 创建所有 actors，并为同一 `(aicore_id, core_type, core_idx)` 建立 `IssueOrderGate`。
4. actor 并发运行并写入 `TraceEvent`。
5. 死锁时保留 partial trace 并追加 `DEADLOCK` violation。
6. `run_rules()` 同时接收 original instructions 和 post-filter flat instructions。

## 4. Layer 3: Trace

模拟跑完后的 trace 是按 logical_clock 排序的事件流：

```python
@dataclass
class TraceEvent:
    core_id: int
    unit: str          # "CUBE.MTE2"/"VEC0.VEC"/...
    iter_ctx: tuple
    kind: str
    args: tuple
    line: int
    clock: int
```

## 5. Layer 4: 规则检查器

当前活跃规则：

| Rule | 输入 | 语义 |
|---|---|---|
| R2 | post-filter flat instructions | `cross_flag mode=2` count 必须符合 C->V broadcast 或 V->C collect |
| R12 | original instructions | intra `set_flag` / `wait_flag` 按 `(src,dst,eid)` 计数必须匹配 |
| R14 | original instructions | 显式 C/V scope 下 intra flag 的 src/dst pipe 必须属于当前 scope |
| R15 | original instructions | `set_cross_flag(pipe, ...)` 的 issuing pipe 必须属于当前 C/V scope |
| R16 | trace | flag 状态机 set->wait、覆盖、空 wait、iter_ctx 关系、完整结束后的 tail pending |
| DEADLOCK | simulator | watchdog 发现无进展，报等待 actor 和源码行 |

R14/R15 检查的是 scope 对 pipe 的拥有关系；`SET_CROSS_FLAG("V", ...)`
在 V scope 合法，因为 tilelang-ascend 允许 PIPE_V 发起 cross event。

## 6. 当前文件结构

| 模块 | 说明 |
|---|---|
| `v2/arch_config.json` | A2/A3 + A5 core topology、pipe mapping、flag topology |
| `v2/model/arch_config.py` | `ArchConfig` / `ActorSpec` / arch loader |
| `v2/model/flag_bus.py` | intra + cross flag async routing |
| `v2/model/unit.py` | Core-local pipe actor |
| `v2/runtime/builtins.py` | DSL builtins and source issue order capture |
| `v2/runtime/runner.py` | `run_dsl()` entry point and actor filtering |
| `v2/runtime/simulator.py` | asyncio simulator, deadlock detection, issue-order gate |
| `v2/rules/` | R2/R12/R14/R15/R16 |
| `v2/tests/` | smoke/core/rule/fixture regression tests |

## 7. 已完成和剩余计划

已完成：

- Core-based actor model。
- intra flag per-Core 隔离。
- `cross_flag mode=2` C->V broadcast / V->C collect。
- same-core source issue ordering。
- R2/R12/R14/R15/R16。
- 29 fixture pytest regression。

剩余：

- `cross_flag mode=0/1` 多核语义。
- v2 fixture rewrite/generation tool。
- 如需恢复 public package API，再封装 `v2.runtime.runner.run_dsl()`。

## 8. 与 v0.1.0 的关系

v0.1.0 的扁平事件流和 `flagdsl.check()` API 已不是当前重构入口。
v2 以并发 actor trace 和 static instruction rules 取代旧 R1/R3/R4/R8-R13
组合。历史 v0 文档仍保留在根目录作为参考。
