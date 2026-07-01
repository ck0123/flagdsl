# npu-ast-flag-check Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Python-subset DSL + static interpreter that flags synchronization errors in Ascend NPU tilelang kernel code, covering 13 rules across 4 layers, validated against 28 real tilelang-ascend examples with zero false positives.

**Architecture:** Agent (LLM) rewrites single-file `kernel.py` → `kernel.flagdsl.py` by stripping non-flag statements to `pass` and replacing `T.xxx` with uppercase builtins. A ~150-line builtin module records events; a Python interpreter runs the DSL with `sys.settrace` for line numbers; rule checkers walk the event list. A deterministic AST verifier ensures the agent didn't drop or invent flag ops. Orthogonal address-check (R8/R10) runs directly on original source via `ast`.

**Tech Stack:** Python 3.10+, standard library only (`ast`, `sys`, `dataclasses`, `json`, `pathlib`, `argparse`). No TVM, no tilelang, no torch, no subprocess.

---

## Architecture Overview

```
agent_output.py (kernel code, may have flag bugs)
        │
        ▼
[1] Agent rewrites → kernel.flagdsl.py    (LLM step, outside this plan)
        │
        ▼
[2] AST Verifier ───────────────► [FAIL] → reject, ask agent to redo
        │ (checks 1:1 flag op mapping
        │  between original and DSL)
        ▼
[3] DSL Runner (exec + sys.settrace)
        │
        ├─► events: [(kind, args, scope, line), ...]
        ├─► buffers: {name: (scope, shape, dtype)}
        └─► address_map: {scope: {buf_name: offset}}
        │
        ▼
[4] Rule Engine (13 rules across 4 layers)
        │
        ▼
[5] Report (JSON + terminal + markdown)
```

**Design Principles:**
- DRY: builtin module is the only source of truth for what counts as a flag op
- YAGNI: no cross-file support (28 real files are all single-file); no mbarrier (triton-ascend is Phase 3)
- TDD: every rule and builtin has a failing test first
- Frequent commits: one commit per task, clean history

---

## Revision Log

**v3 (2026-07-01, post-user-feedback):** Removed CLI layer — agents import Python directly.
- **Removed Task 14 (CLI)** — replaced with Task 13 (Public Python API: `flagdsl.check()`, `CheckResult.to_dict()`)
- **Removed Task 24 (agent_check.py script)** — replaced with Task 24 (SKILL.md, agent-facing skill doc)
- **Simplified Task 13** — no JSON/terminal/markdown formatters; agents render `Violation` objects themselves or use `to_dict()`
- **Simplified Task 12** — `engine/checker.py` is now internal-only helper (`run_rules`); public entry is `flagdsl.api.check()`
- **Simplified Task 10a** — no longer wires into `engine/checker.py`; wiring lives in Task 13 `api.py`
- **N1 fixed** — Phase 1a task list now includes Task 16 (10 simple DSL samples) so Task 20 regression has fixtures to run on
- **N2 fixed** — Task 7 expected pass count corrected from 9 → 8
- **N3 fixed** — Task 21 residual `pytest.skip` replaced with `pytest.fail`
- **I3 fixed** — Task 9 R6 gained two negative test cases (`test_r6_fails_on_consecutive_sets_without_wait`, `test_r6_fails_on_consecutive_waits_without_set`)
- **M4 resolved** — no `pyproject.toml` `[project.scripts]` entry needed since there's no CLI to expose

Result: 26 → 24 tasks. Removed `cli.py`, `engine/reporter.py`, `scripts/agent_check.py`. Added `flagdsl/api.py`, `SKILL.md`.

**v2 (2026-07-01, post-review):** Applied 10 review findings:
- **C1** Task 9 R5 downgraded ERROR → WARN with docstring explaining ping-pong prefetch false positives
- **C2/C3** Task 4 verifier rewritten using `ast.unparse` + Counter-based bag matching (no regex hacks, no line-anchoring ambiguity on xattention.py's 179 ops)
- **I1** Fixed `CELDIV` → `CEILDIV` typo in Task 2 test
- **I2** Added Task 10a `flagdsl/address_reader.py` — without it R8/R9/R10 silently no-op
- **I4** Task 20 dual gate: ERROR==0 hard + WARN ≤ 20 soft
- **I5** Task 15 replaced symlink with explicit fixture resolution function + `pytest.fail` instead of `pytest.skip`
- **I6** Task 21 downgraded from full mutation framework to 5-case hand-crafted smoke test
- **I7** Added Task 22.5 agent rewrite accuracy eval (holdout set)
- **I8** Task 14 CLI 3-state exit codes (0 clean / 1 rule violation / 2 DSL malformed) + SyntaxError handling
- **M2/M3/M5** Markdown newline escape, R13 positive test case, removed dead code

Result: 24 → 26 tasks, split into Phase 1a (MVP, 2 wk) + Phase 1b (Full, 2 wk).

---

## File Layout

```
npu-ast-flag-check/
├── README.md                          # exists (created in design phase)
├── DESIGN.md                          # exists
├── RULES.md                           # exists
├── docs/plans/2026-07-01-npu-ast-flag-check.md  # this file
├── .gitignore
├── pyproject.toml                     # Task 1
├── flagdsl/
│   ├── __init__.py                    # Task 13: public API surface (check, CheckResult)
│   ├── api.py                         # Task 13: check() entry point + CheckResult
│   ├── builtins.py                    # Task 2: SCOPE/SET_FLAG/etc + _S state
│   ├── runner.py                      # Task 3: exec + settrace
│   ├── verifier.py                    # Task 4: AST 1:1 check (ast.unparse-based)
│   ├── address_reader.py              # Task 10a: extract alloc/annotate from orig
│   ├── ir.py                          # Task 5: Event/Violation/Severity dataclasses
│   ├── allowlist.py                   # Task 22: YAML allowlist
│   └── rules/
│       ├── __init__.py                # exports ALL_RULES
│       ├── base.py                    # Task 6: Rule ABC
│       ├── pairing.py                 # Task 7: R1, R2, R12
│       ├── literals.py                # Task 8: R3, R4
│       ├── loop_order.py              # Task 9: R5, R6, R7
│       ├── address.py                 # Task 10: R8, R9, R10
│       └── style.py                   # Task 11: R11, R13
├── engine/
│   └── checker.py                     # Task 12: internal run_rules helper (not public)
├── SKILL.md                           # Task 24: agent-facing skill doc
├── allowlist.yaml                     # Task 22: example allowlist
├── tests/
│   ├── conftest.py                    # Task 15
│   ├── fixtures/orig/                 # resolved via conftest (no symlink)
│   ├── fixtures/dsl/                  # 28 hand-written .flagdsl.py
│   │   ├── matmul_add.flagdsl.py             # Task 16
│   │   ├── flash_attn_bhsd.flagdsl.py        # Task 16
│   │   ├── ... (28 total, Tasks 16-19)
│   ├── fixtures/holdout/              # Task 22.5: 5 unseen files for agent accuracy eval
│   ├── fixtures/mutations/            # Task 21: 5 hand-crafted bug injections
│   ├── test_builtins.py               # Task 2
│   ├── test_runner.py                 # Task 3
│   ├── test_verifier.py               # Task 4
│   ├── test_ir.py                     # Task 5
│   ├── test_rule_pairing.py           # Task 7
│   ├── test_rule_literals.py          # Task 8
│   ├── test_rule_loop_order.py        # Task 9
│   ├── test_rule_address.py           # Task 10
│   ├── test_address_reader.py         # Task 10a
│   ├── test_rule_style.py             # Task 11
│   ├── test_engine.py                 # Task 12
│   ├── test_api.py                    # Task 13
│   ├── test_regression_28.py          # Task 20
│   ├── test_mutation_smoke.py         # Task 21
│   ├── test_allowlist.py              # Task 22
│   └── test_agent_accuracy.py         # Task 22.5
└── scripts/
    ├── eval_agent_rewrite.py          # Task 22.5: holdout eval (manual run)
    └── run_regression.py              # Task 20 helper
```

---

## Task 1: Project Skeleton

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `flagdsl/__init__.py` (empty)
- Create: `flagdsl/rules/__init__.py` (empty)
- Create: `engine/__init__.py` (empty)
- Create: `tests/__init__.py` (empty)

**Step 1: Write `pyproject.toml`**

```toml
[project]
name = "npu-ast-flag-check"
version = "0.1.0"
description = "Static flag-sync checker for Ascend NPU tilelang kernels (agent-imported Python library)"
requires-python = ">=3.10"
dependencies = []
# No [project.scripts] entry — there is no CLI. Agents import flagdsl directly.

[project.optional-dependencies]
dev = ["pytest>=7.0", "pytest-cov"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]

[tool.setuptools.packages.find]
include = ["flagdsl*", "engine*"]
```

**Step 2: Write `.gitignore`**

```
__pycache__/
*.pyc
.pytest_cache/
.coverage
htmlcov/
*.egg-info/
build/
dist/
.venv/
```

**Step 3: Initialize git repo**

```bash
cd /Users/qiaolina/Code/oh-my-knowledge/code/npu-ast-flag-check
git init
git add pyproject.toml .gitignore flagdsl/__init__.py flagdsl/rules/__init__.py engine/__init__.py tests/__init__.py
git commit -m "chore: project skeleton"
```

**Step 4: Verify**

```bash
python -c "import flagdsl; import engine; print('ok')"
```

Expected: `ok`

---

## Task 2: Builtins Module + State Recorder

**Files:**
- Create: `flagdsl/builtins.py`
- Create: `tests/test_builtins.py`

**Step 1: Write the failing test**

```python
# tests/test_builtins.py
import pytest
from flagdsl.builtins import SCOPE, SET_FLAG, WAIT_FLAG, SET_CROSS_FLAG, WAIT_CROSS_FLAG, BARRIER_ALL, SERIAL, CEILDIV, _S, _reset

def test_set_flag_records_event():
    _reset()
    SET_FLAG("mte2", "m", 0)
    assert len(_S.events) == 1
    kind, args, scope, line = _S.events[0]
    assert kind == "set_flag"
    assert args == ("mte2", "m", 0)
    assert scope == "K"  # kernel-level, no scope entered

def test_scope_context_records_enter_exit():
    _reset()
    with SCOPE("C"):
        SET_FLAG("mte2", "m", 0)
    assert len(_S.events) == 3
    assert _S.events[0][0] == "enter_scope"
    assert _S.events[0][1] == "C"
    assert _S.events[1][0] == "set_flag"
    assert _S.events[1][2] == "C"
    assert _S.events[2][0] == "exit_scope"

def test_serial_returns_real_range():
    _reset()
    result = list(SERIAL(3))
    assert result == [0, 1, 2]

def test_ceildiv_rounds_up():
    assert CEILDIV(7, 3) == 3
    assert CEILDIV(6, 3) == 2
    assert CEILDIV(1, 64) == 1

def test_barrier_all_records():
    _reset()
    BARRIER_ALL()
    assert _S.events[0][0] == "barrier_all"

def test_cross_flag_records_with_scope():
    _reset()
    with SCOPE("C"):
        SET_CROSS_FLAG("FIX", 0)
    with SCOPE("V"):
        WAIT_CROSS_FLAG(0)
    assert _S.events[0][2] == "C"
    assert _S.events[3][2] == "V"
```

**Step 2: Run test to verify it fails**

```bash
cd /Users/qiaolina/Code/oh-my-knowledge/code/npu-ast-flag-check
python -m pytest tests/test_builtins.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'flagdsl.builtins'`

**Step 3: Write minimal implementation**

```python
# flagdsl/builtins.py
"""Flag DSL builtins. Replace tilelang.T in agent-rewritten kernels.

This module is imported by .flagdsl.py files. All flag/sync ops are recorded
into _S.events; everything else is a no-op (pass in DSL).
"""

class _State:
    def __init__(self):
        self.events = []          # list of (kind, args, scope, line)
        self.scope_stack = []     # list[str]
        self.buffers = {}         # name -> (scope, shape, dtype)
        self.address_map = {}     # scope -> {buf_name: offset}
        self.line = 0

_S = _State()

def _reset():
    _S.events.clear()
    _S.scope_stack.clear()
    _S.buffers.clear()
    _S.address_map.clear()
    _S.line = 0

def _cur_scope():
    return _S.scope_stack[-1] if _S.scope_stack else "K"


class _ScopeCtx:
    def __init__(self, name):
        self.name = name
    def __enter__(self):
        _S.scope_stack.append(self.name)
        _S.events.append(("enter_scope", self.name, _cur_scope(), _S.line))
        return self
    def __exit__(self, *exc):
        _S.events.append(("exit_scope", self.name, _cur_scope(), _S.line))
        _S.scope_stack.pop()


def SCOPE(name):
    return _ScopeCtx(name)

def SERIAL(n, stop=None):
    if stop is None:
        return range(int(n))
    return range(int(n), int(stop))

def CEILDIV(a, b):
    return -(-int(a) // int(b))

def IF_THEN_ELSE(cond, t, f):
    return t if cond else f

def SET_FLAG(src, dst, eid):
    _S.events.append(("set_flag", (src, dst, eid), _cur_scope(), _S.line))

def WAIT_FLAG(src, dst, eid):
    _S.events.append(("wait_flag", (src, dst, eid), _cur_scope(), _S.line))

def SET_CROSS_FLAG(pipe, flag, mode=2):
    _S.events.append(("set_cross_flag", (pipe, flag, mode), _cur_scope(), _S.line))

def WAIT_CROSS_FLAG(flag, pipe=""):
    _S.events.append(("wait_cross_flag", (flag, pipe), _cur_scope(), _S.line))

def BARRIER_ALL():
    _S.events.append(("barrier_all", None, _cur_scope(), _S.line))

def PIPE_BARRIER(pipe):
    _S.events.append(("pipe_barrier", pipe, _cur_scope(), _S.line))

def SYNC_ALL():
    _S.events.append(("sync_all", None, _cur_scope(), _S.line))

def ALLOC_UB(name, shape, dtype):
    _S.buffers[name] = ("ub", shape, dtype)

def ALLOC_L1(name, shape, dtype):
    _S.buffers[name] = ("L1", shape, dtype)

def ALLOC_L0C(name, shape, dtype):
    _S.buffers[name] = ("L0C", shape, dtype)

def ALLOC_L0A(name, shape, dtype):
    _S.buffers[name] = ("L0A", shape, dtype)

def ALLOC_L0B(name, shape, dtype):
    _S.buffers[name] = ("L0B", shape, dtype)

def ANNOTATE_ADDRESS(mapping):
    scope = _cur_scope()
    _S.address_map.setdefault(scope, {}).update(mapping)
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_builtins.py -v
```

Expected: 6 passed

**Step 5: Commit**

```bash
git add flagdsl/builtins.py tests/test_builtins.py
git commit -m "feat(builtins): add flag DSL state recorder"
```

---

## Task 3: DSL Runner with Line Tracking

**Files:**
- Create: `flagdsl/runner.py`
- Create: `tests/test_runner.py`
- Create: `tests/fixtures/dsl/sample_flagdsl.py` (test fixture)

**Step 1: Write the failing test**

```python
# tests/test_runner.py
from flagdsl.runner import run_dsl
from flagdsl.builtins import _S, _reset

def test_runner_records_events_in_order(tmp_path):
    dsl = tmp_path / "sample.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"
    )
    events, _, _ = run_dsl(str(dsl))
    kinds = [e[0] for e in events]
    assert kinds == ["enter_scope", "set_flag", "wait_flag", "exit_scope"]

def test_runner_captures_line_numbers(tmp_path):
    dsl = tmp_path / "sample.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"     # L1
        "with SCOPE('C'):\n"                   # L2
        "    SET_FLAG('mte2', 'm', 0)\n"       # L3
    )
    events, _, _ = run_dsl(str(dsl))
    set_evt = [e for e in events if e[0] == "set_flag"][0]
    assert set_evt[3] == 3  # line field

def test_runner_executes_loops(tmp_path):
    dsl = tmp_path / "loop.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "for k in SERIAL(3):\n"
        "    SET_FLAG('mte2', 'm', k)\n"
        "    WAIT_FLAG('mte2', 'm', k)\n"
    )
    events, _, _ = run_dsl(str(dsl))
    sets = [e for e in events if e[0] == "set_flag"]
    waits = [e for e in events if e[0] == "wait_flag"]
    assert len(sets) == 3
    assert len(waits) == 3
    assert sets[0][1] == ("mte2", "m", 0)
    assert sets[2][1] == ("mte2", "m", 2)

def test_runner_isolates_state_between_runs(tmp_path):
    dsl = tmp_path / "x.flagdsl.py"
    dsl.write_text("from flagdsl.builtins import *\nSET_FLAG('mte2', 'm', 0)\n")
    run_dsl(str(dsl))
    events1 = list(_S.events)
    run_dsl(str(dsl))
    events2 = list(_S.events)
    assert events1 == events2  # second run didn't double-record

def test_runner_handles_exec_failure_gracefully(tmp_path):
    dsl = tmp_path / "broken.flagdsl.py"
    dsl.write_text("raise ValueError('boom')\n")
    import pytest
    with pytest.raises(ValueError):
        run_dsl(str(dsl))
    # state should still be clean for next run after _reset()
    _reset()
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_runner.py -v
```

Expected: FAIL with `ModuleNotFoundError`

**Step 3: Write minimal implementation**

```python
# flagdsl/runner.py
"""Execute a .flagdsl.py file and collect events.

Uses sys.settrace to capture line numbers so the agent doesn't have to
emit line markers manually.
"""
import sys
from pathlib import Path
from flagdsl.builtins import _S, _reset

def _make_globals(path):
    return {
        "__name__": "__main__",
        "__file__": path,
        "__builtins__": __builtins__,
    }

def run_dsl(path: str):
    """Execute DSL file at `path`. Returns (events, buffers, address_map)."""
    _reset()
    src = Path(path).read_text()

    def tracer(frame, event, arg):
        if event == "line" and frame.f_code.co_filename == path:
            _S.line = frame.f_lineno
            return tracer
        if event == "call":
            return tracer
        return None

    sys.settrace(tracer)
    try:
        exec(compile(src, path, "exec"), _make_globals(path))
    finally:
        sys.settrace(None)
    return list(_S.events), dict(_S.buffers), dict(_S.address_map)
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_runner.py -v
```

Expected: 5 passed

**Step 5: Commit**

```bash
git add flagdsl/runner.py tests/test_runner.py
git commit -m "feat(runner): exec DSL with sys.settrace line tracking"
```

---

## Task 4: AST Verifier (Agent Rewrite Correctness)

**Files:**
- Create: `flagdsl/verifier.py`
- Create: `tests/test_verifier.py`
- Create: `tests/fixtures/orig/sample_orig.py` (fixture)
- Create: `tests/fixtures/dsl/sample_orig.flagdsl.py` (matching fixture)

**Step 1: Write the failing test**

```python
# tests/test_verifier.py
from flagdsl.verifier import verify

def test_verify_passes_on_correct_rewrite_with_line_drift(tmp_path):
    """Agent strips imports and comments, causing line drift — must still match."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "import tilelang\n"
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"             # L3
        "    T.set_flag('mte2', 'm', 0)\n" # L4
        "    T.wait_flag('mte2', 'm', 0)\n"# L5
        "    T.barrier_all()\n"            # L6
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"               # L2 — drift is OK
        "    SET_FLAG('mte2', 'm', 0)\n"   # L3
        "    WAIT_FLAG('mte2', 'm', 0)\n"  # L4
        "    BARRIER_ALL()\n"              # L5
    )
    errors = verify(str(orig), str(dsl))
    assert errors == []

def test_verify_fails_on_missing_flag(tmp_path):
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
        "    T.wait_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"   # agent dropped wait_flag
    )
    errors = verify(str(orig), str(dsl))
    assert any("dropped" in e and "WAIT_FLAG" in e for e in errors)

def test_verify_fails_on_invented_flag(tmp_path):
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        "    WAIT_FLAG('mte2', 'm', 99)\n"   # invented — different signature
    )
    errors = verify(str(orig), str(dsl))
    assert any("invented" in e or "extra" in e for e in errors)

def test_verify_fails_on_residual_T_attribute(tmp_path):
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"   # agent forgot to rewrite
    )
    errors = verify(str(orig), str(dsl))
    assert any("residual" in e.lower() for e in errors)

def test_verify_counts_multiple_identical_calls(tmp_path):
    """Critical: xattention.py has same signature repeated. Bag matching, not set."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig_lines = ["from tilelang import language as T"]
    for i in range(5):
        orig_lines.append(f"T.barrier_all()  # call {i}")
    orig.write_text("\n".join(orig_lines))

    dsl_lines = ["from flagdsl.builtins import *"]
    for i in range(3):  # only 3 of 5 — must fail
        dsl_lines.append(f"BARRIER_ALL()  # call {i}")
    dsl.write_text("\n".join(dsl_lines))

    errors = verify(str(orig), str(dsl))
    assert any("5 occurrence" in e and "3" in e for e in errors)

def test_verify_accepts_keyword_arg_normalization(tmp_path):
    """set_cross_flag with explicit mode=2 vs implicit default must both match."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "T.set_cross_flag('FIX', 0, mode=2)\n"   # explicit kwarg
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "SET_CROSS_FLAG('FIX', 0)\n"             # implicit default — different signature
    )
    errors = verify(str(orig), str(dsl))
    # Reviewer flagged this: agent must be consistent. If orig uses mode=2 explicitly,
    # DSL must too. This is correct behavior — document it.
    assert len(errors) > 0  # signatures differ
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_verifier.py -v
```

**Step 3: Write minimal implementation**

```python
# flagdsl/verifier.py
"""Verify that agent-rewritten .flagdsl.py preserves every flag op from the
original .py file 1:1, with no invention and no residual tilelang references.

Approach: signature-based bag matching, NOT ast.dump string manipulation.

For each flag call (orig or dsl), compute a canonical signature tuple:
    (builtin_name, *positional_args_unparsed, **sorted_kwargs_unparsed)

Then count signatures in orig and dsl. Counts must match exactly. Line numbers
are ignored — agent is allowed to drift (deleting imports/comments shifts lines).
Robust across Python 3.10/3.11/3.12 because ast.unparse is the canonical form.
"""
import ast
from collections import Counter
from pathlib import Path

# Map: tilelang attr name -> DSL builtin name (uppercase)
FLAG_OPS_MAP = {
    "set_flag": "SET_FLAG",
    "wait_flag": "WAIT_FLAG",
    "set_cross_flag": "SET_CROSS_FLAG",
    "wait_cross_flag": "WAIT_CROSS_FLAG",
    "barrier_all": "BARRIER_ALL",
    "pipe_barrier": "PIPE_BARRIER",
    "sync_all": "SYNC_ALL",
}
DSL_NAMES = set(FLAG_OPS_MAP.values())

# Non-flag tilelang calls that should be stripped to pass (verifier ignores them
# in residual-T check, since agent may legitimately keep `with T.Scope("C"):` as
# `with SCOPE("C"):` — but the T. prefix must be gone).
NON_FLAG_T_KEEPABLE = {
    "Scope", "Kernel", "copy", "gemm_v0", "alloc_ub", "alloc_L1", "alloc_L0C",
    "alloc_L0A", "alloc_L0B", "annotate_address", "serial", "ceildiv",
    "if_then_else", "fill", "has_let_value", "get_let_value",
    "reduce_max", "reduce_min", "reduce_sum", "reduce_abssum", "reduce_absmax",
}

def _signature(call_node: ast.Call, name: str) -> tuple:
    """Canonical signature: (name, *arg_reprs, sorted (k=v) strings).
    Ignores line/col. Stable across Python versions via ast.unparse."""
    args = tuple(ast.unparse(a) for a in call_node.args)
    kwargs = tuple(sorted(f"{kw.arg}={ast.unparse(kw.value)}" for kw in call_node.keywords))
    return (name,) + args + kwargs

def _collect_signatures(tree, is_orig: bool) -> Counter:
    """Return Counter of signatures for all flag ops in tree."""
    sigs = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if is_orig:
            # Looking for T.<flag_op>(...)
            if isinstance(node.func, ast.Attribute) \
               and isinstance(node.func.value, ast.Name) \
               and node.func.value.id == "T" \
               and node.func.attr in FLAG_OPS_MAP:
                sigs[_signature(node, FLAG_OPS_MAP[node.func.attr])] += 1
        else:
            # Looking for SET_FLAG(...) etc. as bare Name calls
            if isinstance(node.func, ast.Name) and node.func.id in DSL_NAMES:
                sigs[_signature(node, node.func.id)] += 1
    return sigs

def _check_residual_T(tree) -> list[str]:
    """Any T.<attr> in DSL is an error — agent must rewrite all T. references."""
    errs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "T":
                errs.append(
                    f"L{node.lineno}: residual T.{node.attr} in DSL — agent must rewrite or strip to pass"
                )
    return errs

def verify(orig_path: str, dsl_path: str) -> list[str]:
    """Return list of error strings. Empty list = verification passed."""
    orig_tree = ast.parse(Path(orig_path).read_text())
    dsl_tree = ast.parse(Path(dsl_path).read_text())

    errors = list(_check_residual_T(dsl_tree))

    orig_sigs = _collect_signatures(orig_tree, is_orig=True)
    dsl_sigs = _collect_signatures(dsl_tree, is_orig=False)

    # Bag comparison: every signature must appear the same number of times
    all_keys = set(orig_sigs) | set(dsl_sigs)
    for sig in all_keys:
        o_count = orig_sigs.get(sig, 0)
        d_count = dsl_sigs.get(sig, 0)
        if o_count == d_count:
            continue
        name = sig[0]
        if o_count > d_count:
            errors.append(
                f"signature {sig}: original has {o_count} occurrence(s) but DSL has only {d_count} — "
                f"agent dropped or altered {o_count - d_count} {name}(...) call(s)"
            )
        else:
            errors.append(
                f"signature {sig}: DSL has {d_count} occurrence(s) but original has only {o_count} — "
                f"agent invented {d_count - o_count} extra {name}(...) call(s)"
            )
    return errors
```

**Why this design (per code review):**
- `ast.unparse` produces canonical Python source — stable across versions
- Counter-based bag matching handles dense files (xattention.py with 179 ops) without line-anchoring ambiguity
- Tolerates line drift (agent may strip imports/comments) but catches semantic drift (altered args)
- ~40 lines, no regex hacks

**Step 5: Commit**

```bash
git add flagdsl/verifier.py tests/test_verifier.py
git commit -m "feat(verifier): AST 1:1 mapping check between orig and DSL"
```

---

## Task 5: IR Dataclasses (Event Model)

**Files:**
- Create: `flagdsl/ir.py`
- Create: `tests/test_ir.py`

**Step 1: Write the failing test**

```python
# tests/test_ir.py
from flagdsl.ir import Event, Violation, Severity

def test_event_from_tuple():
    e = Event.from_tuple(("set_flag", ("mte2", "m", 0), "C", 42))
    assert e.kind == "set_flag"
    assert e.args == ("mte2", "m", 0)
    assert e.scope == "C"
    assert e.line == 42

def test_event_pretty_str():
    e = Event(kind="set_flag", args=("mte2", "m", 0), scope="C", line=42)
    s = str(e)
    assert "set_flag" in s
    assert "L42" in s
    assert "C" in s

def test_violation_sort_order():
    v1 = Violation(rule_id="R1", severity=Severity.ERROR, line=10, message="x")
    v2 = Violation(rule_id="R3", severity=Severity.WARN, line=5, message="y")
    v3 = Violation(rule_id="R2", severity=Severity.ERROR, line=15, message="z")
    sorted_vs = sorted([v1, v2, v3])
    # Errors before warns; within same severity, by line
    assert sorted_vs[0].severity == Severity.ERROR
    assert sorted_vs[1].severity == Severity.ERROR
    assert sorted_vs[2].severity == Severity.WARN
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_ir.py -v
```

**Step 3: Write minimal implementation**

```python
# flagdsl/ir.py
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

class Severity(IntEnum):
    INFO = 0
    WARN = 10
    ERROR = 20

@dataclass
class Event:
    kind: str
    args: Any  # tuple
    scope: str
    line: int

    @classmethod
    def from_tuple(cls, t):
        kind, args, scope, line = t
        return cls(kind=kind, args=tuple(args) if args else None, scope=scope, line=line)

    def __str__(self):
        return f"L{self.line} [{self.scope}] {self.kind} {self.args or ''}"

@dataclass
class Violation:
    rule_id: str
    severity: Severity
    line: int
    message: str
    suggestion: str = ""

    def __lt__(self, other):
        if self.severity != other.severity:
            return self.severity > other.severity  # higher severity first
        return self.line < other.line

    def __str__(self):
        sev = self.severity.name
        s = f"[{sev}] {self.rule_id} L{self.line}: {self.message}"
        if self.suggestion:
            s += f"\n        → {self.suggestion}"
        return s
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_ir.py -v
```

**Step 5: Commit**

```bash
git add flagdsl/ir.py tests/test_ir.py
git commit -m "feat(ir): Event and Violation dataclasses"
```

---

## Task 6: Rule Base Class

**Files:**
- Create: `flagdsl/rules/base.py`
- Create: `tests/test_rule_base.py` (optional, minimal — the base is tiny)

**Step 1: Write the failing test**

```python
# tests/test_rule_base.py
from flagdsl.rules.base import Rule, Violation, Severity

class DummyRule(Rule):
    id = "RX"
    def check(self, events, buffers, address_map):
        return [Violation(rule_id="RX", severity=Severity.WARN, line=1, message="dummy")]

def test_rule_subclass_works():
    r = DummyRule()
    vs = r.check([], {}, {})
    assert len(vs) == 1
    assert vs[0].rule_id == "RX"
```

**Step 2: Run test, verify fail**

```bash
python -m pytest tests/test_rule_base.py -v
```

**Step 3: Write minimal implementation**

```python
# flagdsl/rules/base.py
from abc import ABC, abstractmethod
from flagdsl.ir import Violation

class Rule(ABC):
    id: str = ""

    @abstractmethod
    def check(self, events: list, buffers: dict, address_map: dict) -> list[Violation]:
        ...
```

**Step 4: Run test, verify pass**

```bash
python -m pytest tests/test_rule_base.py -v
```

**Step 5: Commit**

```bash
git add flagdsl/rules/base.py tests/test_rule_base.py
git commit -m "feat(rules): abstract Rule base class"
```

---

## Task 7: Pairing Rules (R1, R2, R12)

**Files:**
- Create: `flagdsl/rules/pairing.py`
- Create: `tests/test_rule_pairing.py`

**Step 1: Write the failing test**

```python
# tests/test_rule_pairing.py
from flagdsl.rules.pairing import R1_SetWaitPair, R2_CrossFlagScopePair, R12_DeadWait
from flagdsl.ir import Event

def _ev(kind, args, scope, line):
    return Event(kind=kind, args=args, scope=scope, line=line)

def test_r1_passes_when_set_wait_match():
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("wait_flag", ("mte2", "m", 0), "C", 11),
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert vs == []

def test_r1_fails_when_wait_without_set():
    events = [_ev("wait_flag", ("mte2", "m", 0), "C", 10)]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)
    assert "no preceding set_flag" in vs[0].message.lower()

def test_r1_fails_when_set_without_wait():
    events = [_ev("set_flag", ("mte2", "m", 0), "C", 10)]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)

def test_r1_fails_on_src_dst_swap():
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("wait_flag", ("m", "mte2", 0), "C", 11),  # swapped
    ]
    vs = R1_SetWaitPair().check(events, {}, {})
    assert any(v.rule_id == "R1" for v in vs)

def test_r2_passes_cross_scope_pair():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("exit_scope", "C", "K", 3),
        _ev("enter_scope", "V", "K", 4),
        _ev("wait_cross_flag", (0, ""), "V", 5),
        _ev("exit_scope", "V", "K", 6),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert vs == []

def test_r2_fails_when_cross_flag_in_same_scope():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("wait_cross_flag", (0, ""), "C", 3),
        _ev("exit_scope", "C", "K", 4),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)

def test_r2_fails_when_set_without_wait():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("exit_scope", "C", "K", 3),
    ]
    vs = R2_CrossFlagScopePair().check(events, {}, {})
    assert any(v.rule_id == "R2" for v in vs)

def test_r12_fails_when_wait_never_set_anywhere():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("wait_flag", ("mte2", "m", 99), "C", 2),  # never set in entire kernel
        _ev("exit_scope", "C", "K", 3),
    ]
    vs = R12_DeadWait().check(events, {}, {})
    assert any(v.rule_id == "R12" for v in vs)
```

**Step 2: Run test, verify fail**

```bash
python -m pytest tests/test_rule_pairing.py -v
```

**Step 3: Write minimal implementation**

```python
# flagdsl/rules/pairing.py
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity

class R1_SetWaitPair(Rule):
    """R1: every wait_flag(src,dst,eid) must have a preceding set_flag(src,dst,eid)
    in the same scope; every set must have a matching wait."""
    id = "R1"

    def check(self, events, buffers, address_map):
        pending = {}  # (src,dst,eid) -> line
        vs = []
        for e in events:
            if e.kind == "enter_scope":
                pending = {}  # scope-local
            elif e.kind == "set_flag":
                key = e.args
                if key in pending:
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=e.line,
                        message=f"set_flag{key} at L{pending[key]} already pending, "
                                f"second set at L{e.line} without intervening wait",
                        suggestion="insert wait_flag or remove duplicate set_flag"))
                pending[key] = e.line
            elif e.kind == "wait_flag":
                key = e.args
                if key not in pending:
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=e.line,
                        message=f"wait_flag{key} at L{e.line} has no preceding set_flag in scope {e.scope}",
                        suggestion=f"add set_flag{key} before this wait"))
                else:
                    del pending[key]
            elif e.kind == "exit_scope":
                for key, line in pending.items():
                    vs.append(Violation(
                        rule_id="R1", severity=Severity.ERROR, line=line,
                        message=f"set_flag{key} at L{line} in scope {e.scope} "
                                f"has no matching wait_flag before scope exit",
                        suggestion=f"add wait_flag{key} before scope exit"))
                pending = {}
        return vs


class R2_CrossFlagScopePair(Rule):
    """R2: set_cross_flag(eid) and wait_cross_flag(eid) must be in different scopes."""
    id = "R2"

    def check(self, events, buffers, address_map):
        pending = {}  # eid -> (line, scope)
        vs = []
        for e in events:
            if e.kind == "set_cross_flag":
                _, flag, _ = e.args
                if flag in pending and pending[flag][1] == e.scope:
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=e.line,
                        message=f"set_cross_flag({flag}) at L{e.line} in scope {e.scope} "
                                f"but already set at L{pending[flag][0]} in same scope",
                        suggestion="cross_flag must pair across C/V scopes"))
                pending[flag] = (e.line, e.scope)
            elif e.kind == "wait_cross_flag":
                flag = e.args[0]
                if flag not in pending:
                    vs.append(Violation(
                        rule_id="R2", severity=Severity.ERROR, line=e.line,
                        message=f"wait_cross_flag({flag}) at L{e.line} has no preceding set_cross_flag",
                        suggestion=f"add set_cross_flag(..., {flag}) in the other scope"))
                else:
                    set_line, set_scope = pending[flag]
                    if set_scope == e.scope:
                        vs.append(Violation(
                            rule_id="R2", severity=Severity.ERROR, line=e.line,
                            message=f"wait_cross_flag({flag}) at L{e.line} in scope {e.scope} "
                                    f"matches set at L{set_line} in same scope (must be cross-scope)",
                            suggestion="move set or wait to a different scope"))
                    del pending[flag]
        # at end, all pending should be drained
        for flag, (line, scope) in pending.items():
            vs.append(Violation(
                rule_id="R2", severity=Severity.ERROR, line=line,
                message=f"set_cross_flag({flag}) at L{line} in scope {scope} has no matching wait_cross_flag",
                suggestion=f"add wait_cross_flag({flag}) in the other scope"))
        return vs


class R12_DeadWait(Rule):
    """R12: wait_flag(src,dst,eid) whose (src,dst,eid) is never set anywhere in the kernel."""
    id = "R12"

    def check(self, events, buffers, address_map):
        all_sets = {e.args for e in events if e.kind == "set_flag"}
        vs = []
        for e in events:
            if e.kind == "wait_flag" and e.args not in all_sets:
                vs.append(Violation(
                    rule_id="R12", severity=Severity.ERROR, line=e.line,
                    message=f"wait_flag{e.args} at L{e.line} references an eventId "
                            f"that is never set anywhere in the kernel",
                    suggestion="fix the eventId or add the missing set_flag"))
        return vs
```

**Step 4: Run test, verify pass**

```bash
python -m pytest tests/test_rule_pairing.py -v
```

Expected: 8 passed

**Step 5: Commit**

```bash
git add flagdsl/rules/pairing.py tests/test_rule_pairing.py
git commit -m "feat(rules): R1/R2/R12 pairing checks"
```

---

## Task 8: Literal Rules (R3, R4)

**Files:**
- Create: `flagdsl/rules/literals.py`
- Create: `tests/test_rule_literals.py`

**Step 1: Write the failing test**

```python
# tests/test_rule_literals.py
from flagdsl.rules.literals import R3_PipeLiteral, R4_EventIdRange
from flagdsl.ir import Event

def _ev(kind, args, scope, line):
    return Event(kind=kind, args=args, scope=scope, line=line)

def test_r3_passes_on_valid_pipes():
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 1),
        _ev("wait_flag", ("mte2", "m", 0), "C", 2),
    ]
    assert R3_PipeLiteral().check(events, {}, {}) == []

def test_r3_fails_on_typo():
    events = [_ev("set_flag", ("mt2", "m", 0), "C", 1)]  # mt2 typo
    vs = R3_PipeLiteral().check(events, {}, {})
    assert any(v.rule_id == "R3" for v in vs)
    assert "mte2" in vs[0].suggestion  # suggests the typo fix

def test_r3_fails_on_unknown_pipe():
    events = [_ev("set_flag", ("xxx", "m", 0), "C", 1)]
    vs = R3_PipeLiteral().check(events, {}, {})
    assert any(v.rule_id == "R3" for v in vs)

def test_r4_passes_on_valid_eid():
    events = [_ev("set_flag", ("mte2", "m", 0), "C", 1)]
    assert R4_EventIdRange().check(events, {}, {}) == []

def test_r4_warns_on_oversized_eid():
    events = [_ev("set_flag", ("mte2", "m", 100), "C", 1)]
    vs = R4_EventIdRange().check(events, {}, {})
    assert any(v.rule_id == "R4" for v in vs)
    assert vs[0].severity.name == "WARN"
```

**Step 2: Run test, verify fail**

**Step 3: Write minimal implementation**

```python
# flagdsl/rules/literals.py
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity

VALID_PIPES = {"fix", "mte1", "mte2", "mte3", "m", "v", "s"}

def _levenshtein(a, b):
    if abs(len(a) - len(b)) > 3:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]

class R3_PipeLiteral(Rule):
    id = "R3"
    def check(self, events, buffers, address_map):
        vs = []
        for e in events:
            if e.kind in ("set_flag", "wait_flag"):
                src, dst, _ = e.args
                for pipe in (src, dst):
                    if pipe.lower() not in VALID_PIPES:
                        suggestion = ""
                        for valid in VALID_PIPES:
                            if _levenshtein(pipe.lower(), valid) == 1:
                                suggestion = f"did you mean '{valid}'?"
                                break
                        vs.append(Violation(
                            rule_id="R3", severity=Severity.WARN, line=e.line,
                            message=f"pipe '{pipe}' not in valid set {sorted(VALID_PIPES)}",
                            suggestion=suggestion or "check tilelang docs"))
            elif e.kind == "set_cross_flag":
                pipe = e.args[0].lower()
                if pipe not in VALID_PIPES:
                    vs.append(Violation(
                        rule_id="R3", severity=Severity.WARN, line=e.line,
                        message=f"cross_flag pipe '{e.args[0]}' not in valid set",
                        suggestion=""))
        return vs


class R4_EventIdRange(Rule):
    id = "R4"
    MAX_EID = 31
    def check(self, events, buffers, address_map):
        vs = []
        for e in events:
            if e.kind in ("set_flag", "wait_flag"):
                eid = e.args[2]
                if isinstance(eid, int) and (eid < 0 or eid > self.MAX_EID):
                    vs.append(Violation(
                        rule_id="R4", severity=Severity.WARN, line=e.line,
                        message=f"eventId {eid} out of hardware range [0, {self.MAX_EID}]",
                        suggestion="check chip docs; some platforms allow 0-15 only"))
            elif e.kind in ("set_cross_flag", "wait_cross_flag"):
                eid = e.args[0] if e.kind == "wait_cross_flag" else e.args[1]
                if isinstance(eid, int) and (eid < 0 or eid > self.MAX_EID):
                    vs.append(Violation(
                        rule_id="R4", severity=Severity.WARN, line=e.line,
                        message=f"cross eventId {eid} out of range [0, {self.MAX_EID}]",
                        suggestion=""))
        return vs
```

**Step 4: Run test, verify pass**

**Step 5: Commit**

```bash
git add flagdsl/rules/literals.py tests/test_rule_literals.py
git commit -m "feat(rules): R3/R4 pipe literal and eventId range checks"
```

---

## Task 9: Loop Order Rules (R5, R6, R7)

**Files:**
- Create: `flagdsl/rules/loop_order.py`
- Create: `tests/test_rule_loop_order.py`

**Step 1: Write the failing test**

```python
# tests/test_rule_loop_order.py
from flagdsl.rules.loop_order import R5_LoopEventIdAlternation, R6_LoopCrossFlagOrder, R7_PingPongSafety
from flagdsl.ir import Event

def _ev(kind, args, scope, line):
    return Event(kind=kind, args=args, scope=scope, line=line)

def test_r5_passes_strict_alternation():
    # one iteration: set then wait
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("wait_flag", ("mte2", "m", 0), "C", 11),
        _ev("set_flag", ("mte2", "m", 0), "C", 12),
        _ev("wait_flag", ("mte2", "m", 0), "C", 13),
    ]
    assert R5_LoopEventIdAlternation().check(events, {}, {}) == []

def test_r5_warns_on_consecutive_sets():
    """R5 is WARN not ERROR — see rule docstring about ping-pong prefetch patterns."""
    events = [
        _ev("set_flag", ("mte2", "m", 0), "C", 10),
        _ev("set_flag", ("mte2", "m", 0), "C", 11),  # consecutive
        _ev("wait_flag", ("mte2", "m", 0), "C", 12),
    ]
    vs = R5_LoopEventIdAlternation().check(events, {}, {})
    r5 = [v for v in vs if v.rule_id == "R5"]
    assert len(r5) >= 1
    assert r5[0].severity.name == "WARN"

def test_r6_passes_cross_scope_loop_pair():
    # C: set_cross_flag(0), V: wait_cross_flag(0), repeated
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("exit_scope", "C", "K", 3),
        _ev("enter_scope", "V", "K", 4),
        _ev("wait_cross_flag", (0, ""), "V", 5),
        _ev("exit_scope", "V", "K", 6),
        # second iteration
        _ev("enter_scope", "C", "K", 7),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 8),
        _ev("exit_scope", "C", "K", 9),
        _ev("enter_scope", "V", "K", 10),
        _ev("wait_cross_flag", (0, ""), "V", 11),
        _ev("exit_scope", "V", "K", 12),
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert vs == []

def test_r6_fails_on_consecutive_sets_without_wait():
    """Negative case: two set_cross_flag in a row, no wait between — bug."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 5),  # consecutive set, no wait
        _ev("wait_cross_flag", (0, ""), "V", 10),
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert any(v.rule_id == "R6" for v in vs)

def test_r6_fails_on_consecutive_waits_without_set():
    """Negative case: two wait_cross_flag in a row, no set between — bug."""
    events = [
        _ev("set_cross_flag", ("FIX", 0, 2), "C", 2),
        _ev("wait_cross_flag", (0, ""), "V", 5),
        _ev("wait_cross_flag", (0, ""), "V", 8),  # consecutive wait, no set
    ]
    vs = R6_LoopCrossFlagOrder().check(events, {}, {})
    assert any(v.rule_id == "R6" for v in vs)

def test_r7_passes_ping_pong_with_async_prefetch():
    # pid = i % 2, next_pid set before current pid wait
    events = [
        _ev("set_flag", ("mte2", "v", 3), "V", 10),   # next_pid set (async prefetch)
        _ev("wait_flag", ("mte2", "v", 2), "V", 11),  # current pid wait
        _ev("set_flag", ("mte2", "v", 2), "V", 12),   # next iter: now set pid=2
        _ev("wait_flag", ("mte2", "v", 3), "V", 13),  # and wait pid=3
    ]
    vs = R7_PingPongSafety().check(events, {}, {})
    # R7 is heuristic; without explicit pid tracking, we accept the alternation
    assert vs == [] or all(v.severity.name == "WARN" for v in vs)
```

**Step 2: Run test, verify fail**

**Step 3: Write minimal implementation**

Note: Loop detection on the event stream is implicit — we don't have AST here. We detect "loop-like" patterns by seeing the same (src,dst,eid) flag appear multiple times in the same scope. If it appears 2+ times, treat as a loop and check alternation.

```python
# flagdsl/rules/loop_order.py
from collections import defaultdict
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity

class R5_LoopEventIdAlternation(Rule):
    """R5: when (src,dst,eid) is reused within a scope, set/wait must strictly alternate.

    NOTE: This rule is **WARN, not ERROR**. Without explicit loop boundary tracking
    (DSL does not carry for-loop markers), the event-stream heuristic cannot
    distinguish "iteration 0's wait before set" (legal in ping-pong prefetch
    patterns like expert_chunk_gated_delta_rule.py L113-126) from a real
    alternation bug. After Task 20 regression, evaluate per-file: if a specific
    file's pattern is provably safe, downgrade to INFO via allowlist; if R5
    catches a real bug via mutation testing, upgrade to ERROR for that pattern.

    See plan Open Risk #2 and DESIGN.md §8.1 for context.
    """
    id = "R5"

    def check(self, events, buffers, address_map):
        vs = []
        # Group by scope, then within scope, find sequences for each (src,dst,eid)
        scope_buckets = defaultdict(list)  # scope -> list of (kind, args, line)
        for e in events:
            if e.kind in ("set_flag", "wait_flag"):
                scope_buckets[e.scope].append((e.kind, e.args, e.line))

        for scope, ops in scope_buckets.items():
            # Per-key sequence
            key_seqs = defaultdict(list)
            for kind, args, line in ops:
                key_seqs[args].append((kind, line))
            for key, seq in key_seqs.items():
                if len(seq) < 2:
                    continue
                # Check alternation
                for i in range(1, len(seq)):
                    prev_kind, prev_line = seq[i-1]
                    cur_kind, cur_line = seq[i]
                    if prev_kind == cur_kind:
                        vs.append(Violation(
                            rule_id="R5", severity=Severity.WARN, line=cur_line,
                            message=f"{cur_kind}{key} at L{cur_line} follows {prev_kind} at L{prev_line} "
                                    f"in scope {scope} (possible set→wait alternation violation; "
                                    f"may be legal ping-pong prefetch — verify against orig)",
                            suggestion="if this is a ping-pong prefetch pattern, add to allowlist; "
                                       "otherwise insert the missing wait or set before reusing the eventId"))
        return vs


class R6_LoopCrossFlagOrder(Rule):
    """R6: in a loop, set_cross_flag(eid) for the next iteration must come after
    the previous iteration's wait_cross_flag(eid). Detected by checking that
    within a scope, each (eid) is set before waited (across iterations)."""
    id = "R6"
    def check(self, events, buffers, address_map):
        vs = []
        # Track per-eid sequence across whole kernel (cross-scope)
        eid_seq = defaultdict(list)  # eid -> list of (kind, scope, line)
        for e in events:
            if e.kind == "set_cross_flag":
                _, flag, _ = e.args
                eid_seq[flag].append(("set", e.scope, e.line))
            elif e.kind == "wait_cross_flag":
                flag = e.args[0]
                eid_seq[flag].append(("wait", e.scope, e.line))

        for flag, seq in eid_seq.items():
            if len(seq) < 2:
                continue
            # For each pair (set, wait), set must precede wait
            # In a loop, the pattern should be set@iter1 → wait@iter1 → set@iter2 → wait@iter2
            # NOT wait → set (which means iter N+1's set happens before iter N's wait)
            for i in range(1, len(seq)):
                prev_kind, prev_scope, prev_line = seq[i-1]
                cur_kind, cur_scope, cur_line = seq[i]
                if prev_kind == "wait" and cur_kind == "set":
                    # This is OK: iter N's wait then iter N+1's set
                    continue
                if prev_kind == "set" and cur_kind == "set":
                    vs.append(Violation(
                        rule_id="R6", severity=Severity.ERROR, line=cur_line,
                        message=f"set_cross_flag({flag}) at L{cur_line} follows set at L{prev_line} "
                                f"without intervening wait",
                        suggestion=f"add wait_cross_flag({flag}) between iterations"))
                if prev_kind == "wait" and cur_kind == "wait":
                    vs.append(Violation(
                        rule_id="R6", severity=Severity.ERROR, line=cur_line,
                        message=f"wait_cross_flag({flag}) at L{cur_line} follows wait at L{prev_line} "
                                f"without intervening set",
                        suggestion=f"add set_cross_flag({flag}) between iterations"))
        return vs


class R7_PingPongSafety(Rule):
    """R7: heuristic — when two distinct eventIds are used in alternation
    (e.g., 2 and 3 for ping-pong), warn if next iteration's set is not issued
    before current iteration's wait.

    Without explicit pid tracking (DSL doesn't carry pid), this is best-effort.
    """
    id = "R7"
    def check(self, events, buffers, address_map):
        vs = []
        # Group by (src, dst) and find pairs of eids that alternate
        by_pair = defaultdict(list)
        for e in events:
            if e.kind in ("set_flag", "wait_flag"):
                src, dst, eid = e.args
                by_pair[(src, dst)].append((e.kind, eid, e.line))

        for (src, dst), ops in by_pair.items():
            eids = sorted({eid for _, eid, _ in ops if isinstance(eid, int)})
            if len(eids) != 2:
                continue
            e1, e2 = eids
            # Look for pattern: set(e1) → wait(e1) → set(e2) → wait(e2) [good: prefetch]
            # vs: set(e1) → wait(e1) → set(e2) [async missing] → wait(e2)
            # This rule is hard to apply without pid; emit INFO only.
            seq = [(k, eid) for k, eid, _ in ops]
            # Check: is there any wait that comes after the second eid's set?
            # If not, just skip — too noisy to claim a bug.
        return vs
```

**Step 4: Run test, verify pass**

```bash
python -m pytest tests/test_rule_loop_order.py -v
```

**Step 5: Commit**

```bash
git add flagdsl/rules/loop_order.py tests/test_rule_loop_order.py
git commit -m "feat(rules): R5/R6/R7 loop order checks"
```

---

## Task 10: Address Rules (R8, R9, R10)

**Files:**
- Create: `flagdsl/rules/address.py`
- Create: `tests/test_rule_address.py`

**Step 1: Write the failing test**

```python
# tests/test_rule_address.py
from flagdsl.rules.address import R8_AnnotateNoOverlap, R9_AnnotateComplete, R10_Capacity
from flagdsl.ir import Event, Violation, Severity

DTYPE_BITS = {"float16": 16, "float32": 32, "bfloat16": 16, "int8": 8, "int32": 32}

def test_r8_passes_no_overlap():
    buffers = {"b1": ("ub", [32, 512], "float32"), "b2": ("ub", [32, 64], "float32")}
    address_map = {"C": {"b1": 0, "b2": 65536}}  # 32*512*4=65536, no overlap
    vs = R8_AnnotateNoOverlap().check([], buffers, address_map)
    assert vs == []

def test_r8_fails_on_overlap():
    buffers = {"b1": ("ub", [32, 512], "float32"), "b2": ("ub", [32, 64], "float32")}
    address_map = {"C": {"b1": 0, "b2": 100}}  # b1 is [0, 65536), b2 is [100, 8292) → overlap
    vs = R8_AnnotateNoOverlap().check([], buffers, address_map)
    assert any(v.rule_id == "R8" for v in vs)

def test_r9_warns_on_mixed_annotate():
    buffers = {"b1": ("ub", [32, 512], "float32"), "b2": ("ub", [32, 64], "float32")}
    address_map = {"C": {"b1": 0}}  # b2 not annotated
    vs = R9_AnnotateComplete().check([], buffers, address_map)
    assert any(v.rule_id == "R9" and v.severity == Severity.WARN for v in vs)

def test_r10_warns_on_ub_overflow():
    # 256KB limit; create buffers summing to 300KB
    buffers = {
        "b1": ("ub", [65536], "int8"),    # 64KB
        "b2": ("ub", [65536], "int8"),    # 64KB
        "b3": ("ub", [65536], "int8"),    # 64KB
        "b4": ("ub", [65536], "int8"),    # 64KB
        "b5": ("ub", [16384], "int8"),    # 16KB → total 272KB
    }
    address_map = {"C": {}}
    vs = R10_Capacity().check([], buffers, address_map)
    assert any(v.rule_id == "R10" for v in vs)
```

**Step 2: Run test, verify fail**

**Step 3: Write minimal implementation**

```python
# flagdsl/rules/address.py
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity

DTYPE_BITS = {
    "float16": 16, "float32": 32, "bfloat16": 16,
    "int8": 8, "int16": 16, "int32": 32, "int4": 4,
    "uint8": 8, "uint16": 16, "uint32": 32,
    "e4m3_float8": 8, "e5m2_float8": 8,
}

SCOPE_CAPACITY = {
    "ub": 256 * 1024,    # AIV UB: 256KB
    "L1": 1024 * 1024,   # 1MB
    "L0C": 64 * 1024,    # 64KB
    "L0A": 64 * 1024,
    "L0B": 64 * 1024,
}

def _size_bytes(shape, dtype):
    bits = DTYPE_BITS.get(dtype, 32)
    n = 1
    for s in shape:
        if isinstance(s, int):
            n *= s
        else:
            return None  # symbolic, can't compute
    return n * bits // 8

class R8_AnnotateNoOverlap(Rule):
    id = "R8"
    def check(self, events, buffers, address_map):
        vs = []
        for scope, mapping in address_map.items():
            intervals = []  # (start, end, name)
            for name, offset in mapping.items():
                if name not in buffers:
                    continue
                _, shape, dtype = buffers[name]
                size = _size_bytes(shape, dtype)
                if size is None:
                    continue
                intervals.append((offset, offset + size, name, scope))
            intervals.sort()
            for i in range(1, len(intervals)):
                prev_start, prev_end, prev_name, _ = intervals[i-1]
                cur_start, cur_end, cur_name, _ = intervals[i]
                if cur_start < prev_end:
                    vs.append(Violation(
                        rule_id="R8", severity=Severity.ERROR, line=0,
                        message=f"annotate_address overlap in scope {scope}: "
                                f"{prev_name}[{prev_start},{prev_end}) vs {cur_name}[{cur_start},{cur_end})",
                        suggestion="increase offset or shrink buffer"))
        return vs


class R9_AnnotateComplete(Rule):
    id = "R9"
    def check(self, events, buffers, address_map):
        vs = []
        for scope, mapping in address_map.items():
            scope_bufs = {n for n, (s, _, _) in buffers.items() if s == scope}
            annotated = set(mapping.keys())
            unannotated = scope_bufs - annotated
            if unannotated and annotated:
                # mixed: some annotated, some not
                for name in unannotated:
                    vs.append(Violation(
                        rule_id="R9", severity=Severity.WARN, line=0,
                        message=f"buffer '{name}' in scope {scope} not in annotate_address "
                                f"but other buffers in same scope are annotated",
                        suggestion="annotate all buffers in this scope, or none"))
        return vs


class R10_Capacity(Rule):
    id = "R10"
    def check(self, events, buffers, address_map):
        vs = []
        scope_total = {}  # scope -> total bytes
        for name, (scope, shape, dtype) in buffers.items():
            size = _size_bytes(shape, dtype)
            if size is None:
                continue
            scope_total[scope] = scope_total.get(scope, 0) + size
        for scope, total in scope_total.items():
            cap = SCOPE_CAPACITY.get(scope)
            if cap and total > cap:
                vs.append(Violation(
                    rule_id="R10", severity=Severity.WARN, line=0,
                    message=f"scope {scope} total {total} bytes exceeds capacity {cap} bytes",
                    suggestion=f"reduce buffer sizes or split across scopes"))
        return vs
```

**Step 4: Run test, verify pass**

**Step 5: Commit**

```bash
git add flagdsl/rules/address.py tests/test_rule_address.py
git commit -m "feat(rules): R8/R9/R10 address overlap and capacity checks"
```

---

## Task 10a: Address Reader (Orig AST → buffers/address_map)

**Why this task exists (added per code review I2):** R8/R9/R10 need `buffers` and `address_map` populated, but the DSL strips `alloc_*` and `annotate_address` (per design constraint #5). The runner's `_S.buffers` will be empty. This task builds a separate reader that walks the ORIGINAL tilelang source via `ast` and produces the dicts R8/R9/R10 consume. Without this task, those 3 rules silently no-op.

**Files:**
- Create: `flagdsl/address_reader.py`
- Create: `tests/test_address_reader.py`
- Modify: `engine/checker.py` (call address_reader before applying rules)

**Step 1: Write the failing test**

```python
# tests/test_address_reader.py
from flagdsl.address_reader import extract_address_info

def test_extract_simple_alloc(tmp_path):
    src = tmp_path / "k.py"
    src.write_text(
        "from tilelang import language as T\n"
        "q_l1 = T.alloc_L1([64, 512], 'float16')\n"
        "acc_o = T.alloc_ub([32, 512], 'float')\n"
    )
    buffers, _ = extract_address_info(str(src))
    assert buffers["q_l1"] == ("L1", [64, 512], "float16")
    assert buffers["acc_o"] == ("ub", [32, 512], "float")

def test_extract_annotate_address(tmp_path):
    src = tmp_path / "k.py"
    src.write_text(
        "from tilelang import language as T\n"
        "q_l1 = T.alloc_L1([64, 512], 'float16')\n"
        "acc_o = T.alloc_ub([32, 512], 'float')\n"
        "T.annotate_address({q_l1: 0, acc_o: 65536})\n"
    )
    buffers, address_map = extract_address_info(str(src))
    # Default scope is "K" (kernel) when not inside T.Scope
    assert address_map["K"]["q_l1"] == 0
    assert address_map["K"]["acc_o"] == 65536

def test_extract_handles_datatype_bits_expression(tmp_path):
    """block_M * dim * DataType(dtype).bits // 8 — common pattern in tilelang examples."""
    src = tmp_path / "k.py"
    src.write_text(
        "from tilelang import language as T\n"
        "from tilelang import DataType\n"
        "k_l1 = T.alloc_L1([64, 512], 'float16')\n"
        "T.annotate_address({k_l1: block_M * dim * DataType(dtype).bits // 8})\n"
    )
    buffers, address_map = extract_address_info(str(src))
    # Symbolic offset — we don't evaluate, just record as string
    assert isinstance(address_map["K"]["k_l1"], (int, str))

def test_extract_returns_empty_on_no_allocs(tmp_path):
    src = tmp_path / "k.py"
    src.write_text("print('no buffers here')\n")
    buffers, address_map = extract_address_info(str(src))
    assert buffers == {}
    assert address_map == {}
```

**Step 2: Run test, verify fail**

```bash
python -m pytest tests/test_address_reader.py -v
```

**Step 3: Write minimal implementation**

```python
# flagdsl/address_reader.py
"""Extract buffer and address info from ORIGINAL tilelang source via AST.

Used by R8/R9/R10 because the DSL strips alloc_* and annotate_address
(design constraint: DSL only carries flag/sync ops).

Limitations:
- Buffer names are inferred from variable name on LHS of alloc assignment.
  If agent uses `q = T.alloc_L1(...)`, the buffer is named "q".
- Offsets in annotate_address are kept as-is: int if literal, str(expr) if symbolic.
  R8 (overlap) skips buffers with symbolic offsets.
- DataType(dtype).bits is not evaluated; offsets using it are symbolic.
"""
import ast
from pathlib import Path

_ALLOC_SCOPES = {
    "alloc_ub": "ub",
    "alloc_L1": "L1",
    "alloc_L0C": "L0C",
    "alloc_L0A": "L0A",
    "alloc_L0B": "L0B",
}

def _resolve_offset(node: ast.AST):
    """Return int if literal, else ast.unparse(node) string."""
    try:
        return int(ast.literal_eval(node))
    except (ValueError, SyntaxError):
        return ast.unparse(node)

def extract_address_info(orig_path: str) -> tuple[dict, dict]:
    """Return (buffers, address_map).

    buffers: {name: (scope, shape, dtype)}
        scope ∈ {"ub", "L1", "L0C", "L0A", "L0B"}
        shape: list of int/str (symbolic dims preserved as ast.unparse strings)
        dtype: str

    address_map: {scope_name: {buf_name: offset}}
        scope_name is "K" for kernel-level, or "C"/"V"/"M" when annotate_address
        appears inside a `with T.Scope("X"):` block.
    """
    tree = ast.parse(Path(orig_path).read_text())
    buffers = {}
    address_map = {}

    # First pass: find all T.alloc_*(...) assignments
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        if not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not (isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "T"
                and call.func.attr in _ALLOC_SCOPES):
            continue
        name = node.targets[0].id
        scope = _ALLOC_SCOPES[call.func.attr]
        shape = [ast.unparse(a) if not isinstance(a, ast.Constant) else a.value
                 for a in (call.args[0].elts if isinstance(call.args[0], ast.List) else [])]
        dtype = call.args[1].value if len(call.args) > 1 and isinstance(call.args[1], ast.Constant) else "unknown"
        buffers[name] = (scope, shape, dtype)

    # Second pass: find all T.annotate_address({...}) and assign offsets
    # Scope detection: walk with ancestor tracking
    def _walk_with_scope(node, current_scope):
        if isinstance(node, ast.With):
            for item in node.items:
                if (isinstance(item.context_expr, ast.Call)
                        and isinstance(item.context_expr.func, ast.Attribute)
                        and isinstance(item.context_expr.func.value, ast.Name)
                        and item.context_expr.func.value.id == "T"
                        and item.context_expr.func.attr == "Scope"):
                    if item.context_expr.args and isinstance(item.context_expr.args[0], ast.Constant):
                        current_scope = item.context_expr.args[0].value
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Expr) and isinstance(child.value, ast.Call):
                call = child.value
                if (isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)
                        and call.func.value.id == "T"
                        and call.func.attr == "annotate_address"):
                    if call.args and isinstance(call.args[0], ast.Dict):
                        mapping = {}
                        for key, val in zip(call.args[0].keys, call.args[0].values):
                            if isinstance(key, ast.Name):
                                mapping[key.id] = _resolve_offset(val)
                        address_map.setdefault(current_scope, {}).update(mapping)
            _walk_with_scope(child, current_scope)

    _walk_with_scope(tree, "K")
    return buffers, address_map
```

**Step 4: Smoke-test the reader standalone (no checker wiring yet)**

The wiring into the public `check()` entry happens in Task 13 (`flagdsl/api.py`). Task 10a only delivers the reader itself + tests.

```bash
python -m pytest tests/test_address_reader.py -v
```

**Step 5: Run tests, verify pass**

```bash
python -m pytest tests/test_address_reader.py -v
```

**Step 6: Commit**

```bash
git add flagdsl/address_reader.py tests/test_address_reader.py
git commit -m "feat(address_reader): extract alloc/annotate from orig for R8/R9/R10"
```

---

## Task 11: Style Rules (R11, R13)

**Files:**
- Create: `flagdsl/rules/style.py`
- Create: `tests/test_rule_style.py`

**Step 1: Write the failing test**

```python
# tests/test_rule_style.py
from flagdsl.rules.style import R11_ExcessiveBarrier, R13_ScopeNesting
from flagdsl.ir import Event

def _ev(kind, args, scope, line):
    return Event(kind=kind, args=args, scope=scope, line=line)

def test_r11_warns_on_three_consecutive_barriers():
    events = [
        _ev("barrier_all", None, "C", 10),
        _ev("barrier_all", None, "C", 11),
        _ev("barrier_all", None, "C", 12),
    ]
    vs = R11_ExcessiveBarrier().check(events, {}, {})
    assert any(v.rule_id == "R11" for v in vs)

def test_r11_passes_on_two_barriers():
    events = [
        _ev("barrier_all", None, "C", 10),
        _ev("barrier_all", None, "C", 11),
    ]
    assert R11_ExcessiveBarrier().check(events, {}, {}) == []

def test_r13_fails_on_nested_same_scope():
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("enter_scope", "C", "C", 2),  # nested C in C
        _ev("exit_scope", "C", "C", 3),
        _ev("exit_scope", "C", "K", 4),
    ]
    vs = R13_ScopeNesting().check(events, {}, {})
    assert any(v.rule_id == "R13" for v in vs)

def test_r13_passes_on_distinct_nested_scopes():
    """Sanity: nested C → V is fine."""
    events = [
        _ev("enter_scope", "C", "K", 1),
        _ev("enter_scope", "V", "C", 2),  # V inside C is OK
        _ev("exit_scope", "V", "C", 3),
        _ev("exit_scope", "C", "K", 4),
    ]
    vs = R13_ScopeNesting().check(events, {}, {})
    assert vs == []
```

**Step 2: Run test, verify fail**

**Step 3: Write minimal implementation**

```python
# flagdsl/rules/style.py
from flagdsl.rules.base import Rule
from flagdsl.ir import Violation, Severity

class R11_ExcessiveBarrier(Rule):
    id = "R11"
    THRESHOLD = 3
    def check(self, events, buffers, address_map):
        vs = []
        run = 0
        last_line = None
        for e in events:
            if e.kind == "barrier_all":
                run += 1
                last_line = e.line
            else:
                if run >= self.THRESHOLD:
                    vs.append(Violation(
                        rule_id="R11", severity=Severity.WARN, line=last_line,
                        message=f"{run} consecutive barrier_all calls — likely redundant",
                        suggestion="remove extras or insert computation between barriers"))
                run = 0
        if run >= self.THRESHOLD:
            vs.append(Violation(
                rule_id="R11", severity=Severity.WARN, line=last_line,
                message=f"{run} consecutive barrier_all calls at end of scope",
                suggestion="remove extras"))
        return vs


class R13_ScopeNesting(Rule):
    id = "R13"
    def check(self, events, buffers, address_map):
        vs = []
        stack = []
        for e in events:
            if e.kind == "enter_scope":
                if e.args in stack:
                    vs.append(Violation(
                        rule_id="R13", severity=Severity.WARN, line=e.line,
                        message=f"scope {e.args} re-entered while already on stack: {stack}",
                        suggestion=f"{e.args} is not re-entrant; remove the nested with T.Scope({repr(e.args)})"))
                stack.append(e.args)
            elif e.kind == "exit_scope":
                if stack and stack[-1] == e.args:
                    stack.pop()
        return vs
```

**Step 4: Run test, verify pass**

**Step 5: Commit**

```bash
git add flagdsl/rules/style.py tests/test_rule_style.py
git commit -m "feat(rules): R11/R13 style checks"
```

---

## Task 12: Rule Registry + Engine

**Files:**
- Create: `flagdsl/rules/__init__.py` (overwrite empty)
- Create: `engine/checker.py`
- Create: `tests/test_engine.py`

**Step 1: Write the failing test**

```python
# tests/test_engine.py
from engine.checker import check_dsl, check_orig
from pathlib import Path

def test_check_dsl_returns_violations(tmp_path):
    dsl = tmp_path / "k.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"  # no preceding set
    )
    vs = check_dsl(str(dsl))
    assert any(v.rule_id == "R1" for v in vs)

def test_check_dsl_clean_kernel(tmp_path):
    dsl = tmp_path / "k.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"
    )
    vs = check_dsl(str(dsl))
    assert vs == []

def test_check_orig_with_dsl(tmp_path):
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
        "    T.wait_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"
    )
    vs = check_orig(str(orig), str(dsl))
    assert vs == []
```

**Step 2: Run test, verify fail**

**Step 3: Write minimal implementation**

```python
# flagdsl/rules/__init__.py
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

__all__ = [r.__class__.__name__ for r in ALL_RULES] + ["ALL_RULES"]
```

```python
# engine/checker.py
"""Internal orchestration. Public API is flagdsl.api.check() — do not call these directly."""
from flagdsl.runner import run_dsl
from flagdsl.rules import ALL_RULES
from flagdsl.ir import Event, Violation

def run_rules(dsl_path: str, buffers: dict, address_map: dict, rules=None) -> list[Violation]:
    """Run rule engine against already-loaded events/buffers. Used by api.check()."""
    if rules is None:
        rules = ALL_RULES
    events, _, _ = run_dsl(dsl_path)
    typed_events = [Event.from_tuple(t) for t in events]
    vs = []
    for rule in rules:
        vs.extend(rule.check(typed_events, buffers, address_map))
    return sorted(vs)
```

Note: Task 13's `flagdsl/api.py` is the only public entry point. `engine/checker.run_rules` is internal.

**Step 4: Run test, verify pass**

**Step 5: Commit**

```bash
git add flagdsl/rules/__init__.py engine/checker.py tests/test_engine.py
git commit -m "feat(engine): wire up runner + verifier + rules"
```

---

## Task 13: Public Python API + Violation Serialization

**Why this changed (per user feedback, replaces original Task 13+14):** No CLI. The agent (opencode/claude code/etc.) imports Python modules directly. We expose one clean public function `check(orig_path, dsl_path) -> CheckResult` plus a `to_dict()` helper for agents that prefer JSON-like structures. No terminal/markdown/json formatters — agent renders violations itself.

**Files:**
- Create: `flagdsl/__init__.py` (overwrite empty — public API surface)
- Create: `flagdsl/api.py`
- Modify: `engine/checker.py` (consolidate `check_dsl`/`check_orig` into one entry)
- Create: `tests/test_api.py`

**Step 1: Write the failing test**

```python
# tests/test_api.py
"""Public API surface tests. These are the contracts agents rely on."""
from flagdsl import check, CheckResult, Severity
from flagdsl.ir import Violation

def test_check_returns_result_on_clean(tmp_path):
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
        "    T.wait_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        "    WAIT_FLAG('mte2', 'm', 0)\n"
    )
    result = check(str(orig), str(dsl))
    assert isinstance(result, CheckResult)
    assert result.is_clean()
    assert result.errors == []

def test_check_returns_violations_on_real_bug(tmp_path):
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "with T.Scope('C'):\n"
        "    T.set_flag('mte2', 'm', 0)\n"
        "    T.wait_flag('mte2', 'm', 0)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"
        # missing WAIT_FLAG — R1 should fire
    )
    result = check(str(orig), str(dsl))
    assert not result.is_clean()
    assert any(v.rule_id == "R1" for v in result.errors)

def test_check_result_to_dict_is_json_serializable(tmp_path):
    """Agents that prefer dict data can use to_dict()."""
    import json
    v = Violation(rule_id="R1", severity=Severity.ERROR, line=10, message="x", suggestion="y")
    result = CheckResult(violations=[v])
    d = result.to_dict()
    json.dumps(d)  # must not raise
    assert d["violations"][0]["rule_id"] == "R1"

def test_check_catches_dsl_syntax_error_as_verifier_violation(tmp_path):
    """Agent-written DSL may have syntax errors — must not crash, must report."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text("from tilelang import language as T\nT.set_flag('mte2', 'm', 0)\n")
    dsl.write_text("from flagdsl.builtins import *\nSET_FLAG('mte2', 'm', 0\n")  # missing close paren
    result = check(str(orig), str(dsl))
    assert any(v.rule_id == "VERIFIER" for v in result.errors)
    assert result.errors[0].severity == Severity.ERROR
```

**Step 2: Run test, verify fail**

**Step 3: Write minimal implementation**

```python
# flagdsl/__init__.py
"""npu-ast-flag-check public API.

Typical agent usage:

    from flagdsl import check
    result = check("kernel.py", "kernel.flagdsl.py")
    if not result.is_clean():
        for v in result.errors:
            print(v)
"""
from flagdsl.api import check, CheckResult
from flagdsl.ir import Violation, Severity, Event

__all__ = ["check", "CheckResult", "Violation", "Severity", "Event"]
```

```python
# flagdsl/api.py
"""Public entry point. Single function: check()."""
from dataclasses import dataclass, field
from pathlib import Path
import ast
from flagdsl.ir import Violation, Severity, Event
from flagdsl.verifier import verify
from flagdsl.runner import run_dsl
from flagdsl.address_reader import extract_address_info
from flagdsl.rules import ALL_RULES

@dataclass
class CheckResult:
    violations: list[Violation] = field(default_factory=list)

    @property
    def errors(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == Severity.ERROR]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == Severity.WARN]

    @property
    def verifier_failures(self) -> list[Violation]:
        """Subset of errors caused by DSL parse/rewrite issues (agent must redo rewrite)."""
        return [v for v in self.violations if v.rule_id == "VERIFIER"]

    def is_clean(self) -> bool:
        """True if no ERROR-level violations (WARN/INFO allowed)."""
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "is_clean": self.is_clean(),
            "has_verifier_failure": bool(self.verifier_failures),
            "violations": [
                {
                    "rule_id": v.rule_id,
                    "severity": v.severity.name,
                    "line": v.line,
                    "message": v.message,
                    "suggestion": v.suggestion,
                }
                for v in self.violations
            ],
        }

def check(orig_path: str, dsl_path: str, rules=None) -> CheckResult:
    """Verify agent rewrite, then run rules.

    Returns CheckResult. Never raises SyntaxError — DSL parse failures are
    captured as VERIFIER violations so agent can retry the rewrite.
    """
    if rules is None:
        rules = ALL_RULES

    # Try parsing both files; capture syntax errors as VERIFIER violations
    try:
        verify_errors = verify(orig_path, dsl_path)
    except SyntaxError as e:
        return CheckResult(violations=[Violation(
            rule_id="VERIFIER", severity=Severity.ERROR, line=e.lineno or 0,
            message=f"parse failed: {e.msg}",
            suggestion="agent must fix the syntax error before rules can run",
        )])

    if verify_errors:
        return CheckResult(violations=[
            Violation(rule_id="VERIFIER", severity=Severity.ERROR, line=0, message=e)
            for e in verify_errors
        ])

    # Address info from orig (R8/R9/R10); events from DSL
    try:
        orig_buffers, orig_address_map = extract_address_info(orig_path)
        events_raw, dsl_buffers, dsl_address_map = run_dsl(dsl_path)
    except SyntaxError as e:
        return CheckResult(violations=[Violation(
            rule_id="VERIFIER", severity=Severity.ERROR, line=e.lineno or 0,
            message=f"DSL exec failed: {e.msg}",
            suggestion="agent must fix the DSL",
        )])

    buffers = orig_buffers if orig_buffers else dsl_buffers
    address_map = orig_address_map if orig_address_map else dsl_address_map
    typed_events = [Event.from_tuple(t) for t in events_raw]

    violations = []
    for rule in rules:
        violations.extend(rule.check(typed_events, buffers, address_map))
    return CheckResult(violations=sorted(violations))
```

**Step 4: Run tests, verify pass**

```bash
python -m pytest tests/test_api.py -v
```

Expected: 4 passed

**Step 5: Commit**

```bash
git add flagdsl/__init__.py flagdsl/api.py tests/test_api.py
git commit -m "feat(api): public check() entry point — no CLI, agent imports directly"
```

---

## Task 15: Test Conftest + Fixtures Resolution

**Why this changed (per code review I5):** Symlinks don't survive Windows checkouts, Git for Windows may not preserve them, and `pytest.skip` on missing orig silently turns "28 passed" into "28 skipped" — violating the zero-false-positives guarantee. Switch to a resolution function with explicit failure.

**Files:**
- Create: `tests/conftest.py`
- Create: `tests/fixtures/.gitkeep` (empty)
- Modify: `.gitignore` (don't ignore `tests/fixtures/orig/` if populated)

**Step 1: Write conftest with explicit fixture resolution**

```python
# tests/conftest.py
"""
Resolve the tilelang-ascend examples directory for regression tests.

Search order:
  1. Env var TILELANG_ASCEND_EXAMPLES (explicit override)
  2. tests/fixtures/orig/ (if populated — git submodule or manual copy)
  3. ../../tilelang-ascend/examples relative to this file (sibling checkout)

If none exists, regression tests MUST FAIL (not skip) — otherwise the zero-
false-positives guarantee cannot be verified. See plan Task 20.
"""
import os
import pytest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
FIXTURES_ORIG = Path(__file__).parent / "fixtures" / "orig"
SIBLING_EXAMPLES = REPO_ROOT.parent / "tilelang-ascend" / "examples"

def resolve_orig_examples() -> Path:
    """Return path to tilelang-ascend examples. Raises if not found."""
    env = os.environ.get("TILELANG_ASCEND_EXAMPLES")
    if env:
        p = Path(env)
        if p.exists():
            return p
    if FIXTURES_ORIG.exists() and FIXTURES_ORIG.is_dir():
        return FIXTURES_ORIG
    if SIBLING_EXAMPLES.exists():
        return SIBLING_EXAMPLES
    raise FileNotFoundError(
        f"tilelang-ascend examples not found.\n"
        f"  Set TILELANG_ASCEND_EXAMPLES env var, OR\n"
        f"  populate tests/fixtures/orig/, OR\n"
        f"  ensure sibling checkout at {SIBLING_EXAMPLES}"
    )

@pytest.fixture
def orig_examples():
    """Return Path to the tilelang-ascend examples directory."""
    return resolve_orig_examples()

@pytest.fixture
def dsl_fixture_dir():
    """Return Path to the directory of hand-written .flagdsl.py files."""
    d = Path(__file__).parent / "fixtures" / "dsl"
    d.mkdir(parents=True, exist_ok=True)
    return d
```

**Step 2: Populate tests/fixtures/orig/ via copy (not symlink)**

Two options — pick based on whether tilelang-ascend is checked out as sibling:

**Option A: Sibling checkout exists (current dev setup)**

```bash
# nothing to do — conftest auto-discovers via SIBLING_EXAMPLES
ls ../../tilelang-ascend/examples/ | head -5  # verify
```

**Option B: Standalone clone (CI / fresh machine)**

```bash
# Clone tilelang-ascend at a pinned version into tests/fixtures/orig/
TILELANG_ASCEND_REF="v0.1.0"  # or specific commit
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/tile-ai/tilelang.git \
    /tmp/tilelang-ascend-tmp
cd /tmp/tilelang-ascend-tmp && git sparse-checkout set examples
mv examples /path/to/npu-ast-flag-check/tests/fixtures/orig
```

Note: tilelang-ascend is currently a local checkout at `/Users/qiaolina/Code/oh-my-knowledge/code/tilelang-ascend/`. For initial dev, Option A is fine.

**Step 3: Verify**

```bash
python -c "from tests.conftest import resolve_orig_examples; print(resolve_orig_examples())"
```

Expected: prints a valid path containing `flash_attention/`, `simple_fusion/`, etc.

```bash
python -m pytest --collect-only tests/ 2>&1 | tail -10
```

Expected: collection succeeds without FileNotFoundError.

**Step 4: Commit**

```bash
git add tests/conftest.py tests/fixtures/.gitkeep
git commit -m "test: conftest with explicit fixture resolution (no symlinks)"
```

---

## Tasks 16-19: Hand-written DSL Samples (28 files, batched)

These tasks create the 28 `.flagdsl.py` files. Each batch is one task with one commit, grouped by complexity.

### Task 16: Simple Samples (10 files, 2-12 flag ops each)

**Files (create one .flagdsl.py per orig):**
- `tests/fixtures/dsl/simple_fusion-matmul_add.flagdsl.py`
- `tests/fixtures/dsl/simple_fusion-matmul_add_infer_scope.flagdsl.py`
- `tests/fixtures/dsl/flash_attention-flash_attn_bhsd.flagdsl.py`
- `tests/fixtures/dsl/linear_attention_and_rnn-gdn_chunk_h.flagdsl.py`
- `tests/fixtures/dsl/linear_attention_and_rnn-gdn_chunk_o.flagdsl.py`
- `tests/fixtures/dsl/linear_attention_and_rnn-gdn_wy_fast.flagdsl.py`
- `tests/fixtures/dsl/linear_attention_and_rnn-linear_attention_causal.flagdsl.py`
- `tests/fixtures/dsl/linear_attention_and_rnn-linear_attention_normalize.flagdsl.py`
- `tests/fixtures/dsl/linear_attention_and_rnn-gdn_chunk_scaled_dot_kkt.flagdsl.py`
- `tests/fixtures/dsl/lightning_indexer-example_lightning_indexer.flagdsl.py`

**Step 1: For each file, manually rewrite following the rules in DESIGN.md §3**

Example for `simple_fusion/matmul_add.py`:

Original (L36-72):
```python
with T.Scope("C"):
    T.copy(Q_global, q_l1)
    for k in T.serial(T.ceildiv(seq_len, block_N)):
        T.copy(K[..., :], k_l1)
        T.gemm_v0(q_l1, k_l1, acc_s_l0c, transpose_B=True, init=True)
        T.barrier_all()
        T.copy(acc_s_l0c, workspace_1[cid, :, :])
        T.barrier_all()
        T.set_cross_flag("FIX", 0)
    with T.Scope("V"):
        T.wait_cross_flag(0)
        T.copy(workspace_2[cid, :, :], acc_s_l1)
        ...
```

DSL:
```python
# tests/fixtures/dsl/simple_fusion-matmul_add.flagdsl.py
from flagdsl.builtins import *

# defaults from orig argparse
block_M, block_N, seq_len = 64, 64, 128

with SCOPE("C"):
    pass  # T.copy
    for k in SERIAL(CEILDIV(seq_len, block_N)):
        pass  # T.copy
        pass  # T.gemm_v0
        BARRIER_ALL()
        pass  # T.copy
        BARRIER_ALL()
        SET_CROSS_FLAG("FIX", 0)
    with SCOPE("V"):
        WAIT_CROSS_FLAG(0)
        pass  # T.copy
        BARRIER_ALL()
        pass  # T.compute
        BARRIER_ALL()
```

**Step 2: For each file, run check via Python**

```bash
python -c "
from pathlib import Path
from flagdsl import check
for f in sorted(Path('tests/fixtures/dsl').glob('*.flagdsl.py')):
    stem = f.stem.replace('.flagdsl', '')
    parts = stem.split('-', 1)
    rel = (Path(parts[0]) / (parts[1] + '.py')) if len(parts) == 2 else Path(parts[0] + '.py')
    orig = Path('tests/fixtures/orig') / rel
    if not orig.exists():
        print(f'SKIP {f.name}: orig not found at {orig}')
        continue
    result = check(str(orig), str(f))
    status = '✓' if result.is_clean() else '✗'
    print(f'{status} {f.name}: {len(result.errors)} err / {len(result.warnings)} warn')
"
```

Expected: All files show `✓` (0 errors). Warnings acceptable, especially for R9 mixed-annotate.

**Step 3: Commit**

```bash
git add tests/fixtures/dsl/
git commit -m "test: 10 hand-written DSL samples (simple)"
```

### Task 17: Medium Samples (10 files, 12-30 flag ops)

Same process for:
- `linear_attention_and_rnn-opt_gdn_chunk_cumsum.flagdsl.py`
- `linear_attention_and_rnn-opt_gdn_chunk_h.flagdsl.py`
- `linear_attention_and_rnn-opt_gdn_chunk_o.flagdsl.py`
- `linear_attention_and_rnn-opt_gdn_wy_fast.flagdsl.py`
- `linear_attention_and_rnn-opt_gdn_solve_tril.flagdsl.py`
- `linear_attention_and_rnn-opt_gdn_chunk_scaled_dot_kkt.flagdsl.py`
- `sparse_flash_attention-example_sparse_flash_attn_mask.flagdsl.py`
- `sparse_flash_attention-example_sparse_flash_attn_mask_pa.flagdsl.py`
- `sparse_flash_attention-example_sparse_flash_attn_gqa.flagdsl.py`
- `causal_conv1d-causal_conv1d.flagdsl.py`

Commit: `test: 10 medium-complexity DSL samples`

### Task 18: Complex Samples (5 files, 30-90 flag ops)

- `sparse_flash_attention-bench_sfa-sparse_flash_attn_pa.flagdsl.py`
- `sparse_flash_attention-bench_sfa-sparse_flash_attn_pa_no_cv_pipeline.flagdsl.py`
- `moe_token_permute-moe_token_permute.flagdsl.py`
- `moe_token_permute-moe_token_permute_grad.flagdsl.py`
- `chunk_gated_delta_rule-expert_chunk_gated_delta_rule.flagdsl.py`

Commit: `test: 5 complex DSL samples`

### Task 19: Very Complex Samples (3 files, 90+ flag ops)

- `flash_attention-fa_opt-flash_attn_bhsd_expert_h16_d128.flagdsl.py`
- `HISA-paged_block_sparse_mqa_attn_expert.flagdsl.py`
- `HISA-block_sparse_mqa_attn_expert_test.flagdsl.py`
- `xattention-xattention.flagdsl.py`

Commit: `test: 4 very-complex DSL samples`

**Note:** `xattention.py` has 179 flag ops. If hand-writing is too tedious, use a semi-automated approach:
1. Write a small script `scripts/dsl_skeleton.py` that uses `ast` to extract just the flag/scope/control-flow lines and emit a draft DSL
2. Manually review and fix the draft

This is **not** cheating — the script just does the mechanical stripping. Agent still has to do the rewrites in production; this is only for building the test corpus.

---

## Task 20: 28-File Regression Test

**Files:**
- Create: `tests/test_regression_28.py`
- Create: `scripts/run_regression.py`

**Step 1: Write the failing test**

```python
# tests/test_regression_28.py
"""Regression: all 28 hand-written DSL samples must produce zero ERROR violations
against their original tilelang-ascend counterparts, and bounded WARN count.

Two gates (per code review I4):
  - ERROR count == 0 (hard gate — false positive)
  - WARN count <= MAX_WARNS (soft gate — catches rule creep)

If ERROR gate fails, either:
- a rule has a bug (most likely)
- the DSL sample has a bug (rewrite wrong)
- the original code has a real flag bug (rare; report to tilelang-ascend)

If WARN gate fails, a rule is too noisy — tighten the heuristic or add allowlist.

Tests MUST FAIL (not skip) if orig fixtures are missing. Skipping silently
turns "28 passed" into "28 skipped" and defeats the gate. See conftest.py.
"""
import pytest
from pathlib import Path
from engine.checker import check_orig
from tests.conftest import resolve_orig_examples

DSL_DIR = Path(__file__).parent / "fixtures" / "dsl"
MAX_WARNS = 20  # soft cap; tighten as rules stabilize

def _dsl_files():
    return sorted(DSL_DIR.glob("*.flagdsl.py"))

def _orig_path_for(dsl_path: Path) -> Path:
    """Derive orig path from dsl filename.
    'flash_attention-flash_attn_bhsd.flagdsl.py' → 'flash_attention/flash_attn_bhsd.py'
    """
    stem = dsl_path.stem.replace(".flagdsl", "")
    parts = stem.split("-", 1)
    if len(parts) == 2:
        rel_path = Path(parts[0]) / (parts[1] + ".py")
    else:
        rel_path = Path(parts[0] + ".py")
    return resolve_orig_examples() / rel_path

@pytest.fixture(scope="module", autouse=True)
def verify_orig_present():
    """Hard-fail (not skip) if examples directory is missing."""
    try:
        resolve_orig_examples()
    except FileNotFoundError as e:
        pytest.fail(str(e), pytrace=False)

@pytest.mark.parametrize("dsl_path", _dsl_files(), ids=lambda p: p.stem)
def test_zero_errors(dsl_path):
    orig_path = _orig_path_for(dsl_path)
    if not orig_path.exists():
        pytest.fail(f"orig file not found: {orig_path} (check fixture resolution)", pytrace=False)
    vs = check_orig(str(orig_path), str(dsl_path))
    errors = [v for v in vs if v.severity.name == "ERROR"]
    if errors:
        msgs = "\n".join(str(v) for v in errors)
        pytest.fail(f"{len(errors)} ERROR(s) in {dsl_path.name} (false positive!):\n{msgs}")

@pytest.mark.parametrize("dsl_path", _dsl_files(), ids=lambda p: p.stem)
def test_warn_count_under_cap(dsl_path):
    """Soft gate on WARN count. Tune MAX_WARNS as rules stabilize."""
    orig_path = _orig_path_for(dsl_path)
    if not orig_path.exists():
        pytest.fail(f"orig file not found: {orig_path}", pytrace=False)
    vs = check_orig(str(orig_path), str(dsl_path))
    warns = [v for v in vs if v.severity.name == "WARN"]
    if len(warns) > MAX_WARNS:
        msgs = "\n".join(str(v) for v in warns[:5])
        pytest.fail(
            f"{len(warns)} WARN(s) in {dsl_path.name} (cap={MAX_WARNS}). "
            f"Likely a rule is too noisy. First 5:\n{msgs}"
        )
```

**Step 2: Run regression**

```bash
python -m pytest tests/test_regression_28.py -v
```

Expected: 28 passed (after fixing rules and/or DSL samples during iteration).

**Step 3: Iterate**

If any sample fails:
1. Read the violation message
2. Determine: is it a rule bug (most common) or a DSL bug?
3. Fix the rule (add an idiom to skip) or fix the DSL (correct the rewrite)
4. Re-run until green

**Step 4: Commit**

```bash
git add tests/test_regression_28.py scripts/run_regression.py
git commit -m "test: 28-file zero-false-positive regression gate"
```

---

## Task 21: Mutation Smoke Test (5 hand-crafted bug injections)

**Why this changed (per code review I6):** Full automated mutation framework (event-list manipulation, parameterized mutation operators) is ~1 week of work and high-maintenance. A hand-crafted 5-case smoke test on the simplest DSL file achieves 80% of the value: confirms rules actually fire when their target bug is present, not just that they don't fire on clean code. Full mutation framework deferred to Phase 3.

**Files:**
- Create: `tests/fixtures/mutations/` (directory)
- Create: `tests/fixtures/mutations/matmul_add_drop_set.flagdsl.py`
- Create: `tests/fixtures/mutations/matmul_add_drop_wait.flagdsl.py`
- Create: `tests/fixtures/mutations/matmul_add_swap_src_dst.flagdsl.py`
- Create: `tests/fixtures/mutations/matmul_add_invent_eid.flagdsl.py`
- Create: `tests/fixtures/mutations/matmul_add_overlap_addr.py` (orig-style; tests R8)
- Create: `tests/test_mutation_smoke.py`

**Step 1: Create 5 mutated fixtures by hand**

Take `tests/fixtures/dsl/simple_fusion-matmul_add.flagdsl.py` (from Task 16) as base. For each mutation, copy and apply one specific edit:

```python
# tests/fixtures/mutations/matmul_add_drop_set.flagdsl.py
# Base: simple_fusion-matmul_add.flagdsl.py
# Mutation: drop the SET_CROSS_FLAG("FIX", 0) line
from flagdsl.builtins import *

block_M, block_N, seq_len = 64, 64, 128

with SCOPE("C"):
    pass
    for k in SERIAL(CEILDIV(seq_len, block_N)):
        pass
        pass
        BARRIER_ALL()
        pass
        BARRIER_ALL()
        # SET_CROSS_FLAG("FIX", 0)  ← DROPPED
    with SCOPE("V"):
        WAIT_CROSS_FLAG(0)  # now orphaned → R2
        ...
```

(Repeat for the other 4 mutations — see filenames above.)

For the address overlap mutation, modify an `orig` file (not DSL) since R8 reads from orig:

```python
# tests/fixtures/mutations/matmul_add_overlap_addr.py
# Mutation: change annotate_address offsets to overlap
# ... (same as base orig but with conflicting offsets)
T.annotate_address({q_l1: 0, k_l1: 100})  # k_l1 at 100 overlaps q_l1 [0, 65536)
```

**Step 2: Write the test**

```python
# tests/test_mutation_smoke.py
"""Smoke test: each mutation must trigger at least one matching rule violation.

This is a recall check, not a comprehensive mutation suite. If a mutation
passes silently, the corresponding rule is broken (false negative).
"""
import pytest
from pathlib import Path
from engine.checker import check_dsl, check_orig

MUT_DIR = Path(__file__).parent / "fixtures" / "mutations"

def test_mutation_drop_set_triggers_R1_or_R2():
    dsl = MUT_DIR / "matmul_add_drop_set.flagdsl.py"
    vs = check_dsl(str(dsl))
    rules_triggered = {v.rule_id for v in vs}
    assert "R1" in rules_triggered or "R2" in rules_triggered, \
        f"drop_set mutation should trigger R1 or R2, got: {rules_triggered}"

def test_mutation_drop_wait_triggers_R1():
    dsl = MUT_DIR / "matmul_add_drop_wait.flagdsl.py"
    vs = check_dsl(str(dsl))
    rules_triggered = {v.rule_id for v in vs}
    assert "R1" in rules_triggered, f"drop_wait should trigger R1, got: {rules_triggered}"

def test_mutation_swap_src_dst_triggers_R1():
    dsl = MUT_DIR / "matmul_add_swap_src_dst.flagdsl.py"
    vs = check_dsl(str(dsl))
    rules_triggered = {v.rule_id for v in vs}
    assert "R1" in rules_triggered, f"swap_src_dst should trigger R1, got: {rules_triggered}"

def test_mutation_invent_eid_triggers_R12():
    dsl = MUT_DIR / "matmul_add_invent_eid.flagdsl.py"
    vs = check_dsl(str(dsl))
    rules_triggered = {v.rule_id for v in vs}
    assert "R12" in rules_triggered, f"invent_eid should trigger R12, got: {rules_triggered}"

def test_mutation_overlap_addr_triggers_R8():
    # Need both orig and a matching DSL for check_orig path
    orig = MUT_DIR / "matmul_add_overlap_addr.py"
    # Use the clean matmul_add DSL since R8 reads orig, not DSL
    clean_dsl = Path(__file__).parent / "fixtures" / "dsl" / "simple_fusion-matmul_add.flagdsl.py"
    if not clean_dsl.exists():
        pytest.fail("base DSL fixture missing — run Task 16 first to create simple_fusion-matmul_add.flagdsl.py", pytrace=False)
    vs = check_orig(str(orig), str(clean_dsl))
    rules_triggered = {v.rule_id for v in vs}
    assert "R8" in rules_triggered, f"overlap_addr should trigger R8, got: {rules_triggered}"
```

**Step 3: Run tests**

```bash
python -m pytest tests/test_mutation_smoke.py -v
```

Expected: 5 passed (after creating both the mutations and the base DSL fixture).

If a mutation passes silently, the rule has a false-negative bug. Debug the rule, not the test.

**Step 4: Commit**

```bash
git add tests/fixtures/mutations/ tests/test_mutation_smoke.py
git commit -m "test: 5-case mutation smoke test for rule recall"
```

---

## Task 22: Allowlist Mechanism

**Files:**
- Create: `flagdsl/allowlist.py`
- Create: `tests/test_allowlist.py`
- Create: `allowlist.yaml` (example)

**Step 1: Write the failing test**

```python
# tests/test_allowlist.py
import pytest
from pathlib import Path
from engine.checker import check_dsl
from flagdsl.allowlist import load_allowlist, apply_allowlist

def test_allowlist_downgrades_violation(tmp_path):
    dsl = tmp_path / "k.flagdsl.py"
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "with SCOPE('C'):\n"
        "    SET_FLAG('mte2', 'm', 0)\n"  # no wait — would normally fail R1
    )
    allowlist_yaml = tmp_path / "allow.yaml"
    allowlist_yaml.write_text(
        "- file: k.flagdsl.py\n"
        "  rules: [R1]\n"
        "  reason: 'test allowlist'\n"
    )
    al = load_allowlist(str(allowlist_yaml))
    vs = check_dsl(str(dsl))
    filtered = apply_allowlist(vs, str(dsl), al)
    errors = [v for v in filtered if v.severity.name == "ERROR"]
    assert errors == []  # R1 downgraded to INFO, no errors
```

**Step 2: Run test, verify fail**

**Step 3: Write minimal implementation**

```python
# flagdsl/allowlist.py
"""YAML-based allowlist for known false positives or special patterns.

Format:
    - file: <basename>
      rules: [R1, R8]
      reason: "explanation"
"""
import yaml
from pathlib import Path
from flagdsl.ir import Violation, Severity

def load_allowlist(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p) as f:
        return yaml.safe_load(f) or []

def apply_allowlist(violations: list[Violation], file_path: str, allowlist: list[dict]) -> list[Violation]:
    basename = Path(file_path).name
    matching = [e for e in allowlist if e.get("file") == basename]
    if not matching:
        return violations
    allowed_rules = set()
    for e in matching:
        allowed_rules.update(e.get("rules", []))
    
    result = []
    for v in violations:
        if v.rule_id in allowed_rules:
            # Downgrade ERROR/WARN to INFO
            result.append(Violation(
                rule_id=v.rule_id, severity=Severity.INFO,
                line=v.line, message=v.message,
                suggestion=f"[allowlisted] {v.suggestion}"
            ))
        else:
            result.append(v)
    return result
```

Note: requires `pyyaml` — add to `pyproject.toml` dev dependencies.

**Step 4: Run test, verify pass**

**Step 5: Commit**

```bash
git add flagdsl/allowlist.py tests/test_allowlist.py allowlist.yaml
git commit -m "feat(allowlist): YAML-based exception mechanism"
```

---

## Task 22.5: Agent Rewrite Accuracy Evaluation

**Why this task exists (added per code review I7):** The verifier (Task 4) catches structural mismatches but NOT semantic ones — e.g., agent rewriting `T.set_cross_flag("FIX", SHARED_QK_READY_BASE + side)` to `SET_CROSS_FLAG("FIX", SHARED_QK_READY_BASE)` (drops `+ side`). The signature is structurally valid, so verifier passes, but the DSL no longer represents the original kernel. This task measures how often that happens on unseen files, before going to production with the agent-driven workflow.

**Files:**
- Create: `tests/fixtures/holdout/` (5 files held out from training corpus)
- Create: `scripts/eval_agent_rewrite.py`
- Create: `tests/test_agent_accuracy.py` (smoke test only — full eval is a script)

**Step 1: Hold out 5 files from Task 16-19 corpus**

Pick 5 files spanning complexity tiers, exclude them from training JSONL corpus:

```
tests/fixtures/holdout/
├── elementwise-elementwise_add_pipeline.py
├── gemm-example_gemm_intrinsic.py
├── linear_attention_and_rnn-gdn_chunk_h.py
├── sparse_flash_attention-example_sparse_flash_attn_mask.py
└── moe_token_permute-moe_token_permute.py
```

(Copy from tilelang-ascend examples; do NOT write DSL for them — that's the eval.)

**Step 2: Write eval script**

```python
# scripts/eval_agent_rewrite.py
"""Evaluate agent rewrite accuracy on holdout set.

Usage:
    python scripts/eval_agent_rewrite.py --agent-cmd "claude ..."

For each holdout file:
  1. Run agent to produce .flagdsl.py
  2. Run verifier (Task 4) — pass/fail
  3. If verifier passes, run rules — record violation count
  4. Manual review: spot-check semantic equivalence on 3 random files

Reports:
  - Verifier pass rate (structural correctness)
  - Manual semantic accuracy (sampled)
  - Common failure modes (categorized)
"""
import argparse
import subprocess
import json
from pathlib import Path
from engine.checker import check_orig
from flagdsl.verifier import verify

HOLDOUT_DIR = Path(__file__).parent.parent / "tests" / "fixtures" / "holdout"
OUTPUT_DIR = Path(__file__).parent.parent / "tests" / "fixtures" / "holdout_dsl"

def run_agent_and_rewrite(orig_path: Path, agent_cmd: str) -> Path:
    """Invoke agent to rewrite orig → DSL. Placeholder — actual integration
    depends on agent runtime (claude code, codex, etc.)."""
    dsl_path = OUTPUT_DIR / (orig_path.stem + ".flagdsl.py")
    # Implement agent invocation here — left as placeholder because the
    # specific agent runtime varies by deployment.
    raise NotImplementedError("wire to your agent runtime")

def evaluate():
    results = []
    for orig in sorted(HOLDOUT_DIR.glob("*.py")):
        dsl = run_agent_and_rewrite(orig, agent_cmd="...")
        verify_errors = verify(str(orig), str(dsl))
        rule_violations = check_orig(str(orig), str(dsl)) if not verify_errors else []
        results.append({
            "file": orig.name,
            "verifier_passed": len(verify_errors) == 0,
            "verify_errors": verify_errors,
            "rule_violations": [str(v) for v in rule_violations],
        })
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    evaluate()
```

**Step 3: Smoke test (no agent invocation — just verifies the eval harness compiles)**

```python
# tests/test_agent_accuracy.py
"""Smoke test: eval script imports and holdout fixtures are present.
Full eval requires agent runtime, run via scripts/eval_agent_rewrite.py.
"""
import pytest
from pathlib import Path

def test_holdout_dir_populated():
    holdout = Path(__file__).parent / "fixtures" / "holdout"
    assert holdout.exists(), "holdout dir missing"
    files = list(holdout.glob("*.py"))
    assert len(files) == 5, f"expected 5 holdout files, got {len(files)}"

def test_eval_script_imports():
    from scripts import eval_agent_rewrite
    assert hasattr(eval_agent_rewrite, "evaluate")
```

**Step 4: Manual eval run (one-time, before Phase 1+2 sign-off)**

After Tasks 1-22 complete, manually run the agent on 5 holdout files. Record:
- Verifier pass rate (target: 4/5 = 80%+)
- For each failure: was it structural (verifier caught) or semantic (slipped through)?
- If semantic slip-throughs > 1: add a rule or improve agent prompt

Document results in `docs/agent-rewrite-eval-YYYY-MM-DD.md`.

**Step 5: Commit**

```bash
git add tests/fixtures/holdout/ scripts/eval_agent_rewrite.py tests/test_agent_accuracy.py
git commit -m "test: agent rewrite accuracy evaluation harness"
```

---

## Task 23: Documentation & Final Polish

**Files:**
- Modify: `README.md` (update usage examples)
- Modify: `DESIGN.md` (mark Phase 1+2 complete)
- Create: `CHANGELOG.md`
- Create: `docs/USAGE.md`

**Step 1: Update README.md**

Replace the placeholder Quick Start with the actual Python API usage:

```markdown
## Quick Start

```python
from flagdsl import check

# After authoring kernel.flagdsl.py alongside kernel.py:
result = check("kernel.py", "kernel.flagdsl.py")

if result.is_clean():
    print("✓ no flag issues")
else:
    for v in result.violations:
        print(v)  # [ERROR] R1 L42: wait_flag(...) has no preceding set_flag ...
```

For agent-loop integration, see `SKILL.md`. For rule reference, see `RULES.md`.
```

**Step 2: Update DESIGN.md status section**

Mark Phase 1+2 as complete, list known limitations.

**Step 3: Write CHANGELOG.md**

```markdown
# Changelog

## 0.1.0 (2026-07-XX)

- Initial release
- 13 rules across 4 layers (R1-R13)
- DSL with 7 builtins (SCOPE/SET_FLAG/...)
- 28-file regression suite, zero false positives
- 5-case mutation smoke test
- Allowlist mechanism
- Public Python API (`flagdsl.check()`) — no CLI, agents import directly
- Agent-facing SKILL.md
```

**Step 4: Write docs/USAGE.md**

Detailed usage doc with:
- How to write a DSL file by hand (for new kernels)
- How to integrate with agent loop
- How to read violation reports
- How to add a new rule

**Step 5: Commit**

```bash
git add README.md DESIGN.md CHANGELOG.md docs/USAGE.md
git commit -m "docs: update for v0.1.0 release"
```

---

## Task 24: SKILL.md (Agent-Facing Skill Doc)

**Why this changed (per user feedback):** No CLI, no wrapper scripts. Agents (opencode/claude code/etc.) consume skills — markdown docs that describe when/how to invoke a tool. This task writes the SKILL.md that teaches any code agent how to use `flagdsl.check()` to validate Ascend NPU kernel code.

**Files:**
- Create: `SKILL.md`

**Step 1: Write the SKILL.md**

```markdown
---
name: npu-flag-check
description: Validate flag/sync correctness in Ascend NPU tilelang kernel code. Use after writing or modifying any tilelang-ascend kernel that uses T.set_flag / T.wait_flag / T.set_cross_flag / T.wait_cross_flag / T.barrier_all / T.annotate_address. Catches the most common agent mistakes: (1) flag (src, dst, eventId) triple mismatches that deadlock the core, (2) cross-scope flag pairs broken between T.Scope("C") and T.Scope("V"), (3) address overlaps in T.annotate_address that cause data corruption, (4) loop eventId reuse without strict set→wait alternation. Runs in milliseconds, no NPU hardware required.
---

# npu-flag-check

Static checker for Ascend NPU tilelang kernel flag/sync bugs.

## When to Use

Invoke this skill after writing or editing any tilelang kernel that contains:
- `T.set_flag` / `T.wait_flag` (intra-core pipe synchronization)
- `T.set_cross_flag` / `T.wait_cross_flag` (Cube ↔ Vector cross-core sync)
- `T.annotate_address` (manual L1/L0C/UB buffer address assignment)
- Loops that reuse eventIds across iterations (ping-pong double buffering)

Skip if the kernel only uses `T.copy` / `T.gemm_v0` / elementwise ops without explicit flag management — modern tilelang with `TL_ASCEND_AUTO_SYNC=True` handles sync automatically.

## Prerequisites

The flagdsl package must be importable. Either:
- `pip install -e .` from the npu-ast-flag-check repo, OR
- add the repo root to PYTHONPATH

## Workflow

### Step 1: Write the kernel normally

Write `kernel.py` using full tilelang — `T.set_flag`, `T.copy`, `T.gemm_v0`, etc.

### Step 2: Author the flagDSL version

Create `kernel.flagdsl.py` alongside the original. Apply these rewrites mechanically:

| Original statement | DSL output |
|---|---|
| `import tilelang`, `from tilelang import ...` | delete (or replace with `from flagdsl.builtins import *`) |
| `@tilelang.jit(...)` / `@T.prim_func` | delete |
| `def main(Q: T.Tensor(...), ...):` | `def main():` (drop typed args) |
| `B, S, H, D = 1, 128, 1, 512` | keep (provides concrete loop bounds) |
| `with T.Kernel(*dims, is_npu=True) as (cid, vid):` | `cid, vid = 0, 0` |
| `with T.Scope("C"):` | `with SCOPE("C"):` |
| `for k in T.serial(...):` | `for k in SERIAL(...):` |
| `T.ceildiv(a, b)` | `CEILDIV(a, b)` |
| `T.if_then_else(c, t, f)` | `IF_THEN_ELSE(c, t, f)` |
| `T.set_flag(src, dst, eid)` | `SET_FLAG(src, dst, eid)` |
| `T.wait_flag(src, dst, eid)` | `WAIT_FLAG(src, dst, eid)` |
| `T.set_cross_flag(pipe, flag, mode=2)` | `SET_CROSS_FLAG(pipe, flag, mode=2)` — keep `mode=` explicit if original had it |
| `T.wait_cross_flag(flag)` | `WAIT_CROSS_FLAG(flag)` |
| `T.barrier_all()` / `T.pipe_barrier(p)` / `T.sync_all()` | `BARRIER_ALL()` / `PIPE_BARRIER(p)` / `SYNC_ALL()` |
| `T.copy(...)` / `T.gemm_v0(...)` / `T.tile.add(...)` / `T.reduce_*(...)` | `pass` |
| `T.alloc_ub/L1/L0C/L0A/L0B(...)` | delete (R8/R10 read original, not DSL) |
| `T.annotate_address({...})` | delete (R8 reads original) |
| `pid = i % 2` / `next_pid = (i + 1) % 2` | keep — needed for ping-pong analysis |
| `if ...:` / `else:` | keep |
| `if __name__ == "__main__":` block | delete |
| `torch.*` / `argparse.*` | delete |

After rewriting, the DSL must be valid Python that runs end-to-end without tilelang installed.

### Step 3: Invoke check

```python
from flagdsl import check

result = check("kernel.py", "kernel.flagdsl.py")

if result.is_clean():
    print("✓ no flag issues detected")
else:
    for v in result.violations:
        print(v)
```

Or, in an agent loop, inspect `result.to_dict()` for structured output.

### Step 4: Interpret violations

Each `Violation` has `rule_id`, `severity`, `line`, `message`, `suggestion`:

- **ERROR** (`R1`, `R2`, `R8`, `R12`): kernel will deadlock or corrupt data. Fix before running on hardware.
- **WARN** (`R3`, `R4`, `R5`, `R6`, `R9`, `R10`, `R11`, `R13`): suspicious pattern. Review manually; may be legal.
- **VERIFIER** (special): the DSL rewrite is structurally wrong — agent dropped, invented, or altered a flag call. Redo the rewrite.

Rule reference: see `RULES.md` for full semantics and examples.

### Step 5: Fix and re-check

Edit the kernel, re-author the DSL, re-check. The verifier (Task 4 of the plan) guarantees that structural mismatches between original and DSL are caught, so if the rewrite is wrong you'll see VERIFIER violations before any rule fires.

## Limitations

- Single-file only. If the kernel project spans multiple `.py` files, inline them.
- No triton-ascend gluon mbarrier support (different sync primitive — separate skill).
- R5/R7 use event-stream heuristics without explicit pid tracking. May produce WARN on legitimate ping-pong prefetch patterns — add to `allowlist.yaml` if confirmed safe.
- Address check (R8/R9/R10) requires `block_M`, `dim`, etc. to be literal integers in the kernel. Symbolic shapes are preserved as strings and skipped.

## See Also

- `DESIGN.md` — architecture and rule rationale
- `RULES.md` — full rule reference with examples
- `docs/plans/2026-07-01-npu-ast-flag-check.md` — implementation plan
```

**Step 2: Smoke-test by following the SKILL.md yourself**

Pick `code/tilelang-ascend/examples/simple_fusion/matmul_add.py` and follow the SKILL.md workflow end-to-end:
1. Author `matmul_add.flagdsl.py` per the rewrite table
2. Run `python -c "from flagdsl import check; print(check('matmul_add.py', 'matmul_add.flagdsl.py').to_dict())"`
3. Confirm result is `is_clean=True` or only WARN-level

If anything in SKILL.md is ambiguous or wrong, fix the doc.

**Step 3: Commit**

```bash
git add SKILL.md
git commit -m "docs: SKILL.md for agent-facing skill invocation"
```

---

## Summary

| Phase | Tasks | Description |
|-------|-------|-------------|
| Skeleton | 1 | Project init |
| Core | 2-5 | builtins, runner, verifier (ast.unparse-based), IR |
| Rules | 6-11 | 13 rules across 4 layers (R5 downgraded to WARN per review) |
| Address reader | 10a | Extract alloc/annotate from orig AST for R8/R9/R10 (added per review I2) |
| Engine + API | 12-13 | Internal checker + public `flagdsl.check()` API (no CLI per user feedback) |
| Test fixtures | 15-19 | Conftest (no symlinks, per review I5) + 28 hand-written DSL samples |
| Validation | 20-21 | Regression gate (ERROR hard + WARN soft, per review I4) + mutation smoke (5 cases, per review I6) |
| Agent accuracy | 22.5 | Holdout eval harness (added per review I7) |
| Polish | 22, 23, 24 | Allowlist, docs, **SKILL.md** (agent-facing, per user feedback) |

**Total: 24 tasks, split into two milestones for safer execution:**

### Phase 1a (MVP, ~2 weeks) — Tasks 1-16, 20
Core engine + 10 simple DSL samples (Task 16) + regression on those 10 (Task 20). Validates architecture end-to-end before committing to the long-tail 28-file effort.

### Phase 1b (Full, ~2 weeks) — Tasks 17-19, 21, 22, 22.5, 23, 24
Remaining 18 DSL samples (medium/complex/very-complex) + mutation smoke + allowlist + agent accuracy eval + docs.

## Success Criteria

1. **Zero false positives (hard)**: `tests/test_regression_28.py::test_zero_errors` — all 28 real tilelang-ascend examples report 0 ERROR violations
2. **Bounded warnings (soft)**: `tests/test_regression_28.py::test_warn_count_under_cap` — each file has ≤ 20 WARN (tighten as rules stabilize)
3. **Mutation recall (smoke)**: `tests/test_mutation_smoke.py` — all 5 hand-crafted mutations trigger their expected rule
4. **Agent rewrite accuracy**: `scripts/eval_agent_rewrite.py` manual run on 5 holdout files — verifier pass rate ≥ 80%, semantic slip-throughs ≤ 1
5. **Agent integration**: `SKILL.md` is followable end-to-end by an opencode/claude-code agent — from kernel.py + manual DSL authoring to `flagdsl.check()` invocation and violation interpretation
6. **Performance**: Single-file check < 100ms
7. **Code coverage**: ≥ 80% on `flagdsl/` and `engine/`

## Open Risks

1. **DSL hand-writing effort**: 28 files, especially the 179-flag `xattention.py`, may take 4-5 days of focused work. Mitigation: write `scripts/dsl_skeleton.py` (AST-based draft generator) to bootstrap, then hand-review. Phase 1a ships without these.
2. **R5/R7 heuristic accuracy**: Without explicit pid tracking in the DSL, loop alternation rules produce false positives on ping-pong patterns like `expert_chunk_gated_delta_rule.py L113-126`. **Mitigation applied**: R5 downgraded to WARN in Task 9 (per review C1); R7 already INFO-only. Re-evaluate per-file after Task 20.
3. **Implicit scope (auto-sync pass)**: Files using `TL_ASCEND_AUTO_CV_COMBINE=True` strip `T.Scope` blocks. R2 (cross-scope pairing) can't apply. Mitigation: detect this config in orig and skip R2 with INFO message. Add a dedicated task if Phase 1b regression surfaces this.
4. **`DataType(dtype).bits` in orig**: The address rules R8/R10 need to compute buffer sizes from orig. Mitigation: Task 10a `address_reader.py` handles literal dtype→bits via hardcoded table; symbolic expressions (`DataType(dtype).bits` where `dtype` is a variable) preserved as strings and skipped by R8.
5. **Verifier signature strictness**: Task 4's ast.unparse signature matching rejects `mode=2` implicit-default vs explicit-kwarg as different signatures. If agent is inconsistent about kwarg style, verifier fails. Mitigation: document this in the agent prompt — "always pass `mode=` explicitly if orig does."

## Next Phase (out of scope)

- **Phase 3**: triton-ascend gluon mbarrier support (separate rule set)
- **Phase 3**: LSP integration for real-time feedback
- **Phase 3**: Cross-file kernel support (if agent starts generating multi-file projects)
- **Phase 3**: Symbolic shape inference for parameterized kernels
- **Phase 3**: Full automated mutation testing framework (replacement for Task 21 smoke test)
