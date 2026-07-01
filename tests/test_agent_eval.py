"""Smoke test for agent rewrite eval harness.

Full eval requires agent runtime (skeleton or LLM). This smoke test verifies:
1. Holdout dir is populated
2. eval script imports and has expected API
3. At least 1 file can be processed (skeleton + check) end-to-end
"""
import pytest
from pathlib import Path


HOLDOUT_DIR = Path(__file__).parent / "fixtures" / "holdout"


def test_holdout_dir_populated():
    """All 5 holdout files must be present."""
    assert HOLDOUT_DIR.exists(), "holdout dir missing"
    files = list(HOLDOUT_DIR.glob("*.py"))
    assert len(files) == 5, f"expected 5 holdout files, got {len(files)}"


def test_eval_script_imports():
    """eval_agent_rewrite.py must import without errors."""
    from scripts import eval_agent_rewrite
    assert hasattr(eval_agent_rewrite, "evaluate")
    assert hasattr(eval_agent_rewrite, "run_skeleton_agent")


def test_skeleton_can_process_at_least_one_holdout():
    """At least 1 holdout file must skeleton-generate + check successfully.
    Others may fail due to runtime TypeError (missing kernel params), which
    is expected — full evaluation requires real agent runtime."""
    from scripts.dsl_skeleton import generate
    from flagdsl import check
    from tempfile import NamedTemporaryFile
    import os

    holdout_files = sorted(HOLDOUT_DIR.glob("*.py"))
    successes = 0
    failures = []
    for orig in holdout_files:
        try:
            dsl_src = generate(str(orig))
            with NamedTemporaryFile(mode="w", suffix=".flagdsl.py", delete=False) as f:
                f.write(dsl_src)
                dsl_path = f.name
            try:
                result = check(str(orig), dsl_path)
                if result.is_clean():
                    successes += 1
                else:
                    failures.append(f"{orig.name}: {len(result.errors)} err")
            finally:
                os.unlink(dsl_path)
        except Exception as e:
            failures.append(f"{orig.name}: {type(e).__name__}")

    assert successes >= 1, (
        f"skeleton should successfully process at least 1 holdout file. "
        f"Got {successes}/{len(holdout_files)}. Failures: {failures}"
    )
