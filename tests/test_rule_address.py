from flagdsl.rules.address import R8_AnnotateNoOverlap, R9_AnnotateComplete, R10_Capacity
from flagdsl.ir import Severity


def test_r8_passes_no_overlap():
    buffers = {
        "b1": ("ub", [32, 512], "float32"),  # 65536 B
        "b2": ("ub", [32, 64], "float32"),   # 8192 B
    }
    address_map = {"C": {"b1": 0, "b2": 65536}}
    assert R8_AnnotateNoOverlap().check([], buffers, address_map) == []


def test_r8_fails_on_overlap():
    buffers = {
        "b1": ("ub", [32, 512], "float32"),  # [0, 65536)
        "b2": ("ub", [32, 64], "float32"),   # 8192 B
    }
    address_map = {"C": {"b1": 0, "b2": 100}}  # b2 [100, 8292) overlaps b1
    vs = R8_AnnotateNoOverlap().check([], buffers, address_map)
    assert any(v.rule_id == "R8" for v in vs)


def test_r8_skips_symbolic_offset():
    """Symbolic offsets (strings) can't be evaluated — skip them."""
    buffers = {"b1": ("ub", [32, 512], "float32")}
    address_map = {"C": {"b1": "block_M * 64"}}
    assert R8_AnnotateNoOverlap().check([], buffers, address_map) == []


def test_r8_skips_symbolic_shape():
    buffers = {"b1": ("ub", ["block_M", 64], "float32")}
    address_map = {"C": {"b1": 0}}
    # Can't compute size with symbolic shape → skip
    assert R8_AnnotateNoOverlap().check([], buffers, address_map) == []


def test_r9_warns_on_mixed_annotate():
    """If some buffers in scope are annotated and some aren't — suspect."""
    buffers = {
        "b1": ("ub", [32, 512], "float32"),
        "b2": ("ub", [32, 64], "float32"),
    }
    address_map = {"C": {"b1": 0}}  # b2 not annotated
    vs = R9_AnnotateComplete().check([], buffers, address_map)
    assert any(v.rule_id == "R9" and v.severity == Severity.WARN for v in vs)


def test_r9_passes_when_all_annotated():
    buffers = {"b1": ("ub", [32, 512], "float32"), "b2": ("ub", [32, 64], "float32")}
    address_map = {"C": {"b1": 0, "b2": 65536}}
    assert R9_AnnotateComplete().check([], buffers, address_map) == []


def test_r9_passes_when_none_annotated():
    buffers = {"b1": ("ub", [32, 512], "float32")}
    address_map = {"C": {}}  # nothing annotated — OK, compiler auto-allocates
    assert R9_AnnotateComplete().check([], buffers, address_map) == []


def test_r10_warns_on_ub_overflow():
    """UB cap is 256KB; exceed → warn."""
    buffers = {
        "b1": ("ub", [65536], "int8"),    # 64KB
        "b2": ("ub", [65536], "int8"),    # 64KB
        "b3": ("ub", [65536], "int8"),    # 64KB
        "b4": ("ub", [65536], "int8"),    # 64KB
        "b5": ("ub", [16384], "int8"),    # 16KB → total 272KB
    }
    vs = R10_Capacity().check([], buffers, {"C": {}})
    assert any(v.rule_id == "R10" for v in vs)


def test_r10_passes_under_cap():
    buffers = {"b1": ("ub", [65536], "int8")}  # 64KB
    assert R10_Capacity().check([], buffers, {"C": {}}) == []
