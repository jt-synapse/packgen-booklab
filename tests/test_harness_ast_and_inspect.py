import ast
import sys
from pathlib import Path

from harness import ast_checker, inspect_kit


def test_harness_modules_use_stdlib_only():
    harness_files = list(Path("harness").glob("*.py"))
    assert len(harness_files) > 0
    for path in harness_files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in sys.stdlib_module_names or top == "harness"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in sys.stdlib_module_names or top == "harness"


def test_ast_checker_nodes_calls_operators_and_kwargs():
    res = ast_checker.check_ast_rules(
        "res = [x * 2 for x in range(5)]\n",
        {"require_nodes": ["ListComp"], "forbid_nodes": ["For"]},
    )
    assert res["passed"] is True and res["violations"] == []

    bad_loop = ast_checker.check_ast_rules(
        "out = []\nfor x in range(5):\n    out.append(x)\n",
        {"require_nodes": ["ListComp"], "forbid_nodes": ["For"], "forbid_calls": ["append"]},
    )
    assert bad_loop["passed"] is False
    assert any("ListComp" in v for v in bad_loop["violations"])
    assert any("Line 2" in v and "For" in v for v in bad_loop["violations"])
    assert any("append" in v for v in bad_loop["violations"])

    bitand = ast_checker.check_ast_rules("n = len(a & b)\n", {"require_operators": ["BitAnd"]})
    assert bitand["passed"] is True

    bad_open = ast_checker.check_ast_rules(
        "f = open('a.txt')\n",
        {"require_keyword_args": [{"call": "open", "kwarg": "encoding"}]},
    )
    assert bad_open["passed"] is False
    assert any("encoding" in v for v in bad_open["violations"])

    good_open = ast_checker.check_ast_rules(
        "f = open('a.txt', encoding='utf-8')\n",
        {"require_keyword_args": [{"call": "open", "kwarg": "encoding"}]},
    )
    assert good_open["passed"] is True


def test_ast_checker_edge_cases():
    assert ast_checker.check_ast_rules("x = 1\n", None) == {"passed": True, "violations": []}
    assert ast_checker.check_ast_rules("x = 1\n", {}) == {"passed": True, "violations": []}

    syntax_err = ast_checker.check_ast_rules("def broken(:\n", {"require_nodes": ["FunctionDef"]})
    assert syntax_err["passed"] is False
    assert any("SyntaxError" in v for v in syntax_err["violations"])

    req_call = ast_checker.check_ast_rules(
        "d = {}\nd.setdefault('a', [])\n",
        {"require_calls": ["setdefault"], "forbid_operators": ["Add"]},
    )
    assert req_call["passed"] is True

    forbid_op = ast_checker.check_ast_rules(
        "x = 1 + 2\n",
        {"forbid_operators": ["Add"]},
    )
    assert forbid_op["passed"] is False
    assert any("Line 1" in v and "Add" in v for v in forbid_op["violations"])

    aug_op = ast_checker.check_ast_rules(
        "x += 1\n",
        {"require_operators": ["Add"]},
    )
    assert aug_op["passed"] is True

    cmp_op = ast_checker.check_ast_rules(
        "ok = x is not None and not flag\n",
        {"require_operators": ["IsNot", "And", "Not"]},
    )
    assert cmp_op["passed"] is True


def test_inspect_kit_bytecode_memory_unicode_and_emit():
    bc = inspect_kit.bytecode("t[2] += [50, 60]")
    assert bc["python_version"] == sys.version.split()[0]
    assert len(bc["instructions"]) > 0
    assert {"offset", "opname", "arg", "argrepr", "starts_line", "is_jump_target"}.issubset(
        bc["instructions"][0].keys()
    )

    def sample_fn(x):
        return x + 1

    fn_bc = inspect_kit.bytecode(sample_fn)
    assert fn_bc["python_version"] == sys.version.split()[0]
    assert len(fn_bc["instructions"]) > 0

    shared = [1, 2]
    mem = inspect_kit.memory({"a": shared, "b": shared, "c": (1, 2)})
    by_name = {entry["name"]: entry for entry in mem}
    assert by_name["a"]["shared_with"] == ["b"]
    assert by_name["b"]["shared_with"] == ["a"]
    assert by_name["c"]["shared_with"] == []
    assert by_name["a"]["mutable"] is True
    assert by_name["c"]["mutable"] is False
    assert {"name", "type", "id_hex", "size_bytes", "mutable", "repr", "shared_with"}.issubset(
        by_name["a"].keys()
    )

    uni = inspect_kit.unicode("café\u2603", encodings=("utf-8", "cp1252"))
    assert uni["text"] == "café\u2603"
    assert uni["code_points"][-1]["code_point"] == "U+2603"
    assert uni["code_points"][-1]["name"] == "SNOWMAN"
    assert uni["encodings"]["utf-8"]["error"] is None
    assert uni["encodings"]["utf-8"]["byte_count"] > 0
    assert uni["encodings"]["utf-8"]["hex"] is not None
    assert uni["encodings"]["cp1252"]["error"] is not None  # snowman unencodable in cp1252
    assert uni["encodings"]["cp1252"]["hex"] is None

    inspect_kit.reset_panels()
    assert inspect_kit.collect_panels() == {"bytecode": None, "memory": None, "unicode": None}
    inspect_kit.emit("bytecode", bc)
    assert inspect_kit.collect_panels()["bytecode"] == bc
    inspect_kit.reset_panels()
    assert inspect_kit.collect_panels()["bytecode"] is None
