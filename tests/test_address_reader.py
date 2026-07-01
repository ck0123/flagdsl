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


def test_extract_annotate_address_at_kernel_level(tmp_path):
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


def test_extract_annotate_address_inside_scope(tmp_path):
    src = tmp_path / "k.py"
    src.write_text(
        "from tilelang import language as T\n"
        "q_l1 = T.alloc_L1([64, 512], 'float16')\n"
        "with T.Scope('C'):\n"
        "    T.annotate_address({q_l1: 0})\n"
    )
    _, address_map = extract_address_info(str(src))
    assert address_map.get("C", {}).get("q_l1") == 0


def test_extract_keeps_symbolic_offset_as_string(tmp_path):
    """Symbolic offset expression preserved as ast.unparse string."""
    src = tmp_path / "k.py"
    src.write_text(
        "from tilelang import language as T\n"
        "k_l1 = T.alloc_L1([64, 512], 'float16')\n"
        "T.annotate_address({k_l1: block_M * dim})\n"
    )
    buffers, address_map = extract_address_info(str(src))
    assert isinstance(address_map["K"]["k_l1"], str)
    assert "block_M" in address_map["K"]["k_l1"]


def test_extract_returns_empty_on_no_allocs(tmp_path):
    src = tmp_path / "k.py"
    src.write_text("print('no buffers here')\n")
    buffers, address_map = extract_address_info(str(src))
    assert buffers == {}
    assert address_map == {}


def test_extract_skips_non_T_alloc_calls(tmp_path):
    """T.copy/gemm_v0 don't alloc — must not pollute buffers."""
    src = tmp_path / "k.py"
    src.write_text(
        "from tilelang import language as T\n"
        "q_l1 = T.alloc_L1([64, 512], 'float16')\n"
        "T.copy(q_l1, q_l1)\n"  # not an alloc
    )
    buffers, _ = extract_address_info(str(src))
    assert list(buffers.keys()) == ["q_l1"]
