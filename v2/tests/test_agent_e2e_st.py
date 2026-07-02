"""End-to-end ST: opencode + glm-5.2 + flagdsl v2 skill must catch buggy kernels.

Slow / opt-in layer. Skipped unless RUN_LLM_ST=1 is set in env.

For each buggy tilelang kernel in tests/fixtures/holdout_negative/, this test:
  1. Spawns `opencode run --auto --dir <repo>` with a prompt asking the agent
     to translate the kernel into a .flagdsl.py per .opencode/skills/flagdsl/SKILL.md,
     then run v2.runtime.runner.run_dsl and print the violations.
  2. Captures the agent's full stdout.
  3. Asserts that v2 reported >0 violations AND the expected rule_ids appear.

The agent's translation is non-deterministic, so we don't compare the .flagdsl.py
text — we only check the invariant: "if the kernel is buggy, flagdsl must catch it
after an agent translates it." Flaky LLM behavior should affect translation
details, not whether v2 detects the bug class.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent

HOLDOUT_NEG_DIR = ROOT / "tests" / "fixtures" / "holdout_negative"

# fixture name -> expected rule_ids in v2 violations
EXPECTED_RULES = {
    "elementwise_add_eventid_bug.py": {"R12", "DEADLOCK"},
}

CASES = sorted(HOLDOUT_NEG_DIR.glob("*.py"))

pytestmark = [
    pytest.mark.slow,
    pytest.mark.llm,
    pytest.mark.skipif(
        os.environ.get("RUN_LLM_ST") != "1",
        reason="set RUN_LLM_ST=1 to run opencode+LLM end-to-end ST",
    ),
    pytest.mark.skipif(
        shutil.which("opencode") is None,
        reason="opencode CLI not installed",
    ),
]


def _build_prompt(repo_root: Path, kernel_path: Path, out_dir: Path) -> str:
    dsl_out = out_dir / (kernel_path.stem + ".flagdsl.py")
    runner_out = out_dir / "run_v2.py"
    rel_kernel = kernel_path.relative_to(repo_root)
    return f"""你是一个 tilelang → flagdsl v2 翻译 agent。请严格按以下步骤执行：

1. 阅读 `.opencode/skills/flagdsl/SKILL.md`（flagdsl v2 官方 skill 说明）。
2. 阅读 `{rel_kernel}`（原始 tilelang kernel）。
3. 严格按 SKILL.md "Author or inspect a .flagdsl.py fixture" 翻译表，
   把它翻译成 v2 风格 .flagdsl.py，输出到 `{dsl_out}`。
   关键规则：
   - 第 1 行必须是 `from v2.runtime.builtins import *`
   - 只保留与同步相关操作（set_flag/wait_flag/set_cross_flag/wait_cross_flag/barrier/sync/scope）
   - `T.copy`/`T.gemm`/elementwise/reduce 改成 `pass`
   - 删除 tensor allocations、decorators（@tilelang.jit/@T.prim_func/@T.macro）、torch setup、argparse、`if __name__ == "__main__"` 块
   - 保留 scalar assignments 和 loop bounds（stages、VEC_NUM、vec_proc、cur、nxt 等）
   - macro 调用要展开（init_flag()/clear_flag() 内容直接 inline）
   - **重要**：忠实保留原始 kernel 的所有 event id（包括看起来"可能错"的 id），不要尝试修复 bug，原样翻译。
4. 创建 `{runner_out}`，内容：
   ```python
   import sys
   sys.path.insert(0, ".")
   from v2.runtime.runner import run_dsl
   trace, sim, violations = run_dsl("{dsl_out}", stall_limit=300, wait_timeout=0.5)
   print("TRACE_LEN", len(trace))
   print("ALL_DONE", all(a.done.is_set() for a in sim.actors))
   print("VIOLATION_COUNT", len(violations))
   for v in violations:
       print("VIOLATION", v)
   ```
5. 执行 `python3 {runner_out}`，把完整 stdout 输出。
6. 最后总结：flagdsl 是否识别出问题（violation 数 > 0 即"识别出问题"）。

不要修改 SKILL.md、v2/ 下任何源码，也不要碰 tests/fixtures/dsl/ 下任何现有 fixture。
"""


def _parse_opencode_output(stdout: str) -> dict:
    """Extract v2 runner metrics from opencode agent stdout."""
    def _grep_int(pattern: str) -> int:
        m = re.search(pattern, stdout)
        return int(m.group(1)) if m else -1

    violation_lines = re.findall(r"^VIOLATION\b.*$", stdout, re.MULTILINE)
    rule_ids = set()
    for line in violation_lines:
        m = re.search(r"\b(R\d+|DEADLOCK)\b", line)
        if m:
            rule_ids.add(m.group(1))
    return {
        "trace_len": _grep_int(r"TRACE_LEN\s+(\d+)"),
        "all_done": "ALL_DONE True" in stdout,
        "violation_count": _grep_int(r"VIOLATION_COUNT\s+(\d+)"),
        "rule_ids": rule_ids,
    }


@pytest.mark.parametrize("kernel", CASES, ids=lambda p: p.name)
def test_opencode_agent_catches_bug(kernel, tmp_path):
    expected = EXPECTED_RULES.get(kernel.name)
    assert expected is not None, (
        f"{kernel.name} missing from EXPECTED_RULES mapping; add expected rule_ids"
    )

    prompt = _build_prompt(ROOT, kernel, tmp_path)
    proc = subprocess.run(
        ["opencode", "run", "--auto", "--dir", str(ROOT), prompt],
        capture_output=True,
        text=True,
        timeout=600,
    )
    combined = proc.stdout + "\n" + proc.stderr

    assert proc.returncode == 0, (
        f"opencode run failed (exit {proc.returncode}):\n{combined[-2000:]}"
    )

    parsed = _parse_opencode_output(combined)
    assert parsed["violation_count"] > 0, (
        f"{kernel.name}: agent run reported 0 violations but kernel is buggy.\n"
        f"parsed={parsed}\nlast 2000 chars of output:\n{combined[-2000:]}"
    )
    missing = expected - parsed["rule_ids"]
    assert not missing, (
        f"{kernel.name}: expected rules {expected}, got {parsed['rule_ids']}; "
        f"missing {missing}"
    )
