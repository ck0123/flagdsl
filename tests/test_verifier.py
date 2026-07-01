from flagdsl.verifier import verify


def test_verify_passes_on_correct_rewrite_with_line_drift(tmp_path):
    """Agent strips imports/comments causing line drift — must still match."""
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
        "with SCOPE('C'):\n"               # L2 — drift OK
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
        "    WAIT_FLAG('mte2', 'm', 99)\n"   # invented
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
    """Critical: xattention.py has same flag signature repeated. Bag matching, not set.
    Note: barrier_all is excluded from strict verification, so we use set_flag here."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig_lines = ["from tilelang import language as T"]
    for i in range(5):
        orig_lines.append(f"T.set_flag('mte2', 'm', {i})")
    # all 5 have different eid (0-4), so 5 distinct signatures
    orig.write_text("\n".join(orig_lines))

    dsl_lines = ["from flagdsl.builtins import *"]
    for i in range(3):  # only 3 of 5 — must fail
        dsl_lines.append(f"SET_FLAG('mte2', 'm', {i})")
    dsl.write_text("\n".join(dsl_lines))

    errors = verify(str(orig), str(dsl))
    # Some signatures (eid 3 and 4) dropped
    assert len(errors) >= 2
    assert any("dropped" in e and "SET_FLAG" in e for e in errors)


def test_verify_rejects_kwarg_style_difference(tmp_path):
    """set_cross_flag with explicit mode=2 vs implicit default must both match.
    Reviewer flagged: agent must be consistent about kwarg style."""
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
    assert len(errors) > 0  # signatures differ


def test_verify_normalizes_commutative_expressions(tmp_path):
    """Critical: `pid + 2` and `2 + pid` should produce the same signature.

    Without normalization, agent writing `2 + pid` when orig has `pid + 2`
    would falsely fail verifier. This blocks symbolic eventIds.
    """
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "T.set_flag('mte2', 'v', pid + 2)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "SET_FLAG('mte2', 'v', 2 + pid)\n"   # commutative reordering
    )
    errors = verify(str(orig), str(dsl))
    assert errors == [], f"expected normalization to make these equivalent, got: {errors}"


def test_verify_normalizes_complex_expression(tmp_path):
    """`a + b + c` permutations normalize."""
    orig = tmp_path / "k.py"
    dsl = tmp_path / "k.flagdsl.py"
    orig.write_text(
        "from tilelang import language as T\n"
        "T.set_flag('mte2', 'v', base + offset + 1)\n"
    )
    dsl.write_text(
        "from flagdsl.builtins import *\n"
        "SET_FLAG('mte2', 'v', 1 + offset + base)\n"
    )
    errors = verify(str(orig), str(dsl))
    assert errors == [], f"expected normalization to handle multi-operand, got: {errors}"
