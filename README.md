# npu-ast-flag-check

一个针对 Ascend NPU kernel 代码（tilelang-ascend / triton-ascend）的**纯 AST 静态 flag 验证器**。

## 为什么需要

Ascend NPU 上的高性能 kernel（attention / chunked linear attention / GDR 等）为了榨取 Cube 与 Vector 阵列的并发，会大量使用硬件 flag 同步原语：

```python
T.set_flag("mte2", "m", 0)
T.wait_flag("mte2", "m", 0)
T.set_cross_flag("FIX", 0)
T.wait_cross_flag(0)
T.barrier_all()
T.annotate_address({q_l1: 0, k_l1: 65536, ...})
```

这些 flag 的特征：

- **三元组耦合**：`(src_pipe, dst_pipe, eventId)` 三个维度必须严格匹配，错一个就死锁或踩内存
- **跨核配对**：`set_cross_flag` 在 `Scope("C")` 里发的 flag，必须在 `Scope("V")` 里 `wait_cross_flag`，反过来也是
- **地址 flag**：`T.annotate_address` 把 buffer 手钉到 L1/L0C/UB 的固定偏移，重叠就是数据踩踏
- **循环复用陷阱**：在 `for k in T.serial(...)` 里复用同一 eventId，必须严格 `set → wait → set → wait` 交替，异步发射时尤其脆弱
- **ping-pong 双缓冲**：`pid = i % 2`、`next_pid = (i+1) % 2` 配套的 set/wait 顺序错一个就死锁

agent 写这种代码时**最常见的失败模式**就是 flag：参数对错、scope 混用、地址重叠、循环 eventId 复用顺序反了。一个 set_flag 写错位置，整张卡可能直接挂死，且报错信息毫无线索。

## 它做什么 / 不做什么

**做：**

- 解析 `.py` 源文件（不执行），抽出 `T.set_flag / wait_flag / set_cross_flag / wait_cross_flag / barrier_all / pipe_barrier / annotate_address / Scope / Kernel / alloc_*` 调用的结构
- 抽象成"骨架 IR"：保留控制流（for / if / with Scope）、标量赋值、flag 操作；剥除 copy / gemm / tile.xxx / reduce_xxx 等实际计算（保留为占位符）
- 在骨架上跑 flag 数据流分析，按规则集检查
- 输出 JSON + markdown 报告，列出每条违反的规则、位置、修复建议

**不做：**

- 不做代码正确性验证（不跑、不编译、不查数值）
- 不做性能分析
- 不做 backend/codegen 验证（那是 tilelang 编译器的事）
- 不做 triton-ascend 的 gluon mbarrier 验证（那是另一套原语，见下文「适用范围」）

## 一分钟上手

```bash
# 检查单个文件
python -m npu_ast_flag_check check code/tilelang-ascend/examples/flash_attention/flash_attn_bhsd.py

# 检查目录下所有 *.py
python -m npu_ast_flag_check check code/tilelang-ascend/examples/flash_attention/

# 输出骨架 IR（调试用）
python -m npu_ast_flag_check dump-ir examples/flash_attention/flash_attn_bhsd.py
```

典型输出：

```
[FAIL] examples/flash_attention/flash_attn_bhsd.py
  R1  line 100  wait_flag("mte2","m",0) has no preceding set_flag with same (src,dst,eventId)
                  in scope C  →  expected set_flag("mte2","m",0) before this point
  R5  line 184  loop k: eventId 1 reused without strict set→wait alternation
                  iter 0: set@L184, wait@L186  ok
                  iter 1: wait@L186 (no set between) ← FAIL
  R7  line 62   annotate_address overlap: acc_s_ub (offset=66048, size=8192) 
                  overlaps with m_i_prev (offset=74240) only 64B gap, need 8192B
Summary: 3 violations / 1 warning
```

## 适用范围

**支持（Phase 1）：**
- `tilelang-ascend` 的 `T.prim_func` + `T.Kernel(is_npu=True)` 代码
- 全部 NPU flag / scope / address 原语

**部分支持（Phase 2）：**
- `tilelang-ascend` 的 `T.shmem_put_nbi / shmem_get_nbi` 等多 PE flag
- 跨 kernel flag（host 侧 event）

**不直接支持（Phase 3，需另立项）：**
- `triton-ascend` 的 gluon `mbarrier` / `tma` 原语——这是不同抽象层级的同步（CUDA mbarrier 风格），需要单独的 mbarrier 状态机

## 设计文档

- [DESIGN.md](./DESIGN.md) —— 详细设计：AST 抽象、IR 模型、规则集、实现路径、roadmap
- [RULES.md](./RULES.md) —— 检查规则全集（每条规则的语义、反例、误报边界）

## 状态

Phase 0（设计阶段），具体进度见 [DESIGN.md § Roadmap](./DESIGN.md#roadmap)。
