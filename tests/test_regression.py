"""Phase 1a regression: all 10 hand-written DSL samples must produce zero ERROR
violations against their original tilelang-ascend counterparts, and bounded WARN.

Phase 1b will extend to 28 files (Tasks 17-19 in plan).
"""
import pytest
from pathlib import Path

from flagdsl import check
from tests.conftest import resolve_orig_examples

DSL_DIR = Path(__file__).parent / "fixtures" / "dsl"
MAX_WARNS = 20  # soft cap; tighten as rules stabilize


def _dsl_files():
    return sorted(DSL_DIR.glob("*.flagdsl.py"))


def _orig_path_for(dsl_path: Path):
    """Derive orig path from dsl filename.
    'flash_attention-flash_attn_bhsd.flagdsl.py' → 'flash_attention/flash_attn_bhsd.py'
    'linear_attention_and_rnn-gdn-gdn_chunk_h.flagdsl.py'
        → 'linear_attention_and_rnn/gdn/gdn_chunk_h.py'
    """
    stem = dsl_path.stem.replace(".flagdsl", "")
    parts = stem.split("-", 1)
    if len(parts) != 2:
        return None
    first, rest = parts
    examples = resolve_orig_examples()
    # Try 1-level: first/rest.py
    p1 = examples / first / (rest + ".py")
    if p1.exists():
        return p1
    # Try 2-level: split rest on first dash; first/X_rest.../X_rest....py
    if "-" in rest:
        sub, rest2 = rest.split("-", 1)
        # try first/sub/rest2.py
        p2 = examples / first / sub / (rest2 + ".py")
        if p2.exists():
            return p2
        # try first/sub/sub_rest2.py  (where rest = sub-rest2 like "gdn-chunk_o")
        p3 = examples / first / sub / (rest + ".py")
        if p3.exists():
            return p3
    # 2-level walk: try first/X/rest.py for each subdir X
    if (examples / first).is_dir():
        for sub in (examples / first).glob("*/"):
            candidate = sub / (rest + ".py")
            if candidate.exists():
                return candidate
    return None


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
    if orig_path is None or not orig_path.exists():
        pytest.fail(f"orig file not found for {dsl_path.name}", pytrace=False)
    result = check(str(orig_path), str(dsl_path))
    errors = result.errors
    if errors:
        msgs = "\n".join(str(v) for v in errors)
        pytest.fail(f"{len(errors)} ERROR(s) in {dsl_path.name} (false positive!):\n{msgs}")


@pytest.mark.parametrize("dsl_path", _dsl_files(), ids=lambda p: p.stem)
def test_warn_count_under_cap(dsl_path):
    """Soft gate on WARN count. Tune MAX_WARNS as rules stabilize."""
    orig_path = _orig_path_for(dsl_path)
    if orig_path is None or not orig_path.exists():
        pytest.fail(f"orig file not found for {dsl_path.name}", pytrace=False)
    result = check(str(orig_path), str(dsl_path))
    warns = result.warnings
    if len(warns) > MAX_WARNS:
        msgs = "\n".join(str(v) for v in warns[:5])
        pytest.fail(
            f"{len(warns)} WARN(s) in {dsl_path.name} (cap={MAX_WARNS}). "
            f"Likely a rule is too noisy. First 5:\n{msgs}"
        )
