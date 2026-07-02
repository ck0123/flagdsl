# Ascend 数据流参考

> **用途**：flagdsl R2/R6 规则校验时的硬件语义参考。
> 来源：`code/akg/akg_agents/python/akg_agents/op/resources/docs/hardware/Ascend*.md` + `code/asc-devkit/docs/guide/算子实践参考/SIMD算子性能优化/矩阵计算/通过BT-Buffer实现高效的bias计算.md` + 用户校准。

## A2 / A3 数据流表

```
from ╲ to │  GM    │  L1   │ L0A/B  │  BT   │  L0C  │  UB
──────────┼────────┼───────┼────────┼───────┼───────┼───────
 GM       │   —    │ MTE2  │   —    │   —   │   —   │ MTE2
 L1       │  MTE3  │   —   │ MTE1   │ MTE1  │   —   │   —
 L0A/B    │   —    │   —   │   —    │   —   │ CUBE  │   —
 BT       │   —    │   —   │   —    │   —   │ CUBE  │   —
 L0C      │FixPipe │FixPipe│   —    │   —   │   —   │   —
 UB       │ MTE3   │   —   │   —    │   —   │   —   │   —
```

### A2/A3 关键约束

- **L1 ↔ UB 无直连**：L1 不能直达 UB，UB 也不能直达 L1。Cube 侧（L1/L0A/B/L0C）和 VEC 侧（UB）要交换数据，必须绕 GM。
- **L0C → UB 无 FixPipe 直达**：Cube 结果给 VEC 必须走 L0C →(FixPipe)→ GM →(MTE2)→ UB。
- **L1 → GM 走 MTE3**：L1 可以回写 GM（与 UB→GM 共用 MTE3 搬出单元）。

## A5 数据流表

```
from ╲ to │  GM    │  L1   │ L0A/B  │  BT   │  L0C  │  UB
──────────┼────────┼───────┼────────┼───────┼───────┼───────
 GM       │   —    │ MTE2  │   —    │   —   │   —   │ MTE2
 L1       │  MTE3  │   —   │ MTE1   │ MTE1  │   —   │ MTE1
 L0A/B    │   —    │   —   │   —    │   —   │ CUBE  │   —
 BT       │   —    │   —   │   —    │   —   │ CUBE  │   —
 L0C      │FixPipe │FixPipe│   —    │   —   │   —   │FixPipe
 UB       │ MTE3   │ MTE3  │   —    │   —   │   —   │   —
```

### A5 相对 A2/A3 的关键变化

- **L1 → UB 新增 MTE1 直达**：Cube 侧数据可以直接喂给 VEC 侧，不必绕 GM。
- **L0C → UB 新增 FixPipe 直达**：Cube 结果可以直接 FixPipe 到 UB，并带随路 NZ→ND、量化/反量化、ReLU 变换。这是 A5 上 C→V 跨 scope 的最优路径。
- **UB → L1 新增 MTE3 直达**：VEC 侧数据可以直接回写 L1，供 CUBE 复用。

## 存储单元说明

| 单元 | 角色 | A2/A3 容量 | A5 容量 | 备注 |
|---|---|---|---|---|
| GM | 全局内存 | 32-64GB | 96GB | 设备主存，全核共享 |
| L1 | Cube 侧缓存 | 1MB | 512KB | 从 GM 搬入或回写 GM |
| L0A/L0B | Cube 输入 buffer | 64KB | 64KB | 存左右矩阵，CUBE 输入 |
| BT (BiasTable) | bias 缓存 | — | — | TPosition C2，物理上与 L0C 共享或独立，存小块 bias |
| L0C | Cube 输出 buffer | 128KB | 256KB | CUBE 结果累加 |
| UB | Vector 侧 buffer | 192-256KB | 248KB | VEC 计算的工作区 |

## 搬运单元语义

- **MTE1**：L1 → L0A/L0B/BT（A2/A3/A5 共有）；L1 → UB（**仅 A5**）
- **MTE2**：GM → L1 / GM → UB（核外搬入）
- **MTE3**：UB → GM / L1 → GM（A2/A3/A5 共有）；UB → L1（**仅 A5**）
- **FixPipe**：L0C → L1 / GM（A2/A3/A5 共有）；L0C → UB（**仅 A5**），可随路 NZ→ND、量化/反量化、ReLU
- **CUBE**：L0A + L0B（+ BT）→ L0C（矩阵乘 + bias 累加，非搬运）
- **VEC**：UB 上的 elementwise 运算（向量计算）
- **Scalar**：标量运算单元（地址计算、循环控制、set_flag/wait_flag 的发起与接收）。能与 MTE2 / MTE3 / VEC 互相 set/wait flag。在 flag 流水里常用于 V self-sync（V 通过 Scalar pipe 给自己发 flag 做 1-cycle 延迟）或 V↔MTE2/MTE3 的中转

## Unit 清单（按 arch）

### A2/A3
- **C scope**：MTE2（load）、MTE1（load）、CUBE（compute）、FixPipe（store）
- **V scope**：VEC（compute）、Scalar（compute）、MTE3（store）

### A5
- **C scope**：MTE2、MTE1、CUBE、FixPipe
- **V scope**：VEC0、VEC1、Scalar、MTE3

## Flag 同步拓扑（intra-core，按 arch_config.intra_flag_pairs）

### A2/A3
- MTE2 ↔ MTE1, MTE2 ↔ VEC, MTE2 ↔ Scalar
- MTE1 → CUBE
- CUBE → FixPipe
- FixPipe ↔ VEC, FixPipe ↔ Scalar
- VEC ↔ MTE3, VEC ↔ Scalar
- Scalar ↔ MTE2, Scalar ↔ VEC, Scalar ↔ MTE3
- MTE3 ↔ MTE2, MTE3 ↔ Scalar

### A5
- MTE2 ↔ MTE1, MTE2 ↔ VEC0, MTE2 ↔ VEC1, MTE2 ↔ Scalar
- MTE1 → CUBE
- CUBE → FixPipe
- FixPipe ↔ VEC0, FixPipe ↔ VEC1, FixPipe ↔ Scalar
- VEC0 ↔ MTE3, VEC0 ↔ Scalar
- VEC1 ↔ MTE3, VEC1 ↔ Scalar
- Scalar ↔ MTE2, Scalar ↔ VEC0, Scalar ↔ VEC1, Scalar ↔ MTE3
- MTE3 ↔ MTE2, MTE3 ↔ Scalar

## flagdsl 校验要点

### R2 (cross_flag scope 配对) 应考虑的路径约束

- **C Scope** 涉及的搬运单元：MTE1（L1→L0A/B/BT，A5 还含 L1→UB）、MTE2（GM→L1）、CUBE、FixPipe（L0C→L1/GM，A5 还含 L0C→UB）
- **V Scope** 涉及的搬运单元：MTE2（GM→UB）、MTE3（UB→GM，A5 还含 UB→L1）、VEC（UB elementwise）、Scalar（标量 + flag 中转）
- **C→V 跨 scope 直达路径**：
  - A2/A3：**无直达**，必须绕 GM（L0C→FixPipe→GM→MTE2→UB）
  - A5：FixPipe (L0C→UB) 是唯一合法直达路径
- **V→C 跨 scope 直达路径**：
  - A2/A3：**无直达**，必须绕 GM（UB→MTE3→GM→MTE2→L1）
  - A5：MTE3 (UB→L1) 是直达路径

### R6 (cross-scope 时序检查) 的关键依赖

- **A5 上 C→V 同步点**：C scope 的 FixPipe (L0C→UB) 完成后，V scope 才能在 UB 读到数据 → `set_cross_flag("fix", eid, mode=2)` + `wait_cross_flag(eid)`
- **A2/A3 上 C→V 同步点**：C scope 的 FixPipe→GM 完成 + V scope 的 MTE2 (GM→UB) 启动前 → cross_flag 在 C 的 FixPipe 之后 set，V 的 MTE2 之前 wait；中间还可能需要 barrier_all 保证 GM 可见
- **V→C 同步点**：V 的 MTE3 (UB→GM) 完成后，C 的 MTE2 (GM→L1) 之前 wait

### mode 参数语义（set_cross_flag 第三参数）

- 0 = 所有 AIC/AIV 之间
- 1 = 同组 AIV 之间
- 2 = 同组 AIC 和 AIV 之间（默认）

**flagdsl 当前未建模 mode**：R2 只用 flag id 做配对主键，不区分 mode。如果同一 kernel 同时使用 `set_cross_flag("fix", 0, mode=1)` 和 `set_cross_flag("fix", 0, mode=2)`，会被误判为同一个 flag。这是待补的校验缺口。

## 几条主路径（用于人工对照）

### A2/A3

1. **纯 Cube 路径**：GM →(MTE2)→ L1 →(MTE1)→ L0A/B →(CUBE)→ L0C →(FixPipe)→ GM
2. **Cube→Vec 路径**：GM →(MTE2)→ L1 →(MTE1)→ L0A/B →(CUBE)→ L0C →(FixPipe)→ GM →(MTE2)→ UB →(MTE3)→ GM
3. **带 bias 的 Cube 路径**：GM →(MTE2)→ L1 →(MTE1)→ BT →(CUBE)→ L0C →(FixPipe)→ GM
4. **纯 Vec 路径**：GM →(MTE2)→ UB →(MTE3)→ GM

### A5

1. **纯 Cube 路径**：GM →(MTE2)→ L1 →(MTE1)→ L0A/B →(CUBE)→ L0C →(FixPipe)→ GM
2. **Cube→Vec 路径（直达）**：GM →(MTE2)→ L1 →(MTE1)→ L0A/B →(CUBE)→ L0C →(FixPipe)→ UB →(MTE3)→ GM
3. **带 bias 的 Cube 路径**：GM →(MTE2)→ L1 →(MTE1)→ BT →(CUBE)→ L0C →(FixPipe)→ GM/UB
4. **纯 Vec 路径**：GM →(MTE2)→ UB →(MTE3)→ GM
5. **L1↔UB 直连**：L1 →(MTE1)→ UB；UB →(MTE3)→ L1
