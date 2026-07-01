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
    """Return path to tilelang-ascend examples. Raises FileNotFoundError if missing."""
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
