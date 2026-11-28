from harness import test_exec


def test_check_optional_packages():
    assert test_exec.check_optional_packages(["json", "nonexistent_pkg_xyz_999"]) == [
        "nonexistent_pkg_xyz_999"
    ]
    assert test_exec.check_optional_packages([]) == []


def test_run_test_code_doctests_and_assertions():
    mod = test_exec.load_submission_module("def double(x):\n    return x * 2\n")
    mixed_tests = (
        ">>> double(21)\n42\n"
        ">>> double('ab')  # doctest: +ELLIPSIS\n'a...'\n\n"
        "def test_zero():\n    assert double(0) == 0\n"
    )
    res = test_exec.run_test_code(mod, mixed_tests)
    assert res["passed"] is True and res["total"] == 3 and res["failures"] == []

    bad = test_exec.run_test_code(mod, ">>> double(2)\n999\n")
    assert bad["passed"] is False and len(bad["failures"]) == 1


def test_run_test_code_top_level_assertions_and_isolation():
    mod_a = test_exec.load_submission_module("STATE = [1]\ndef push(x):\n    STATE.append(x)\n")
    mod_b = test_exec.load_submission_module("STATE = [1]\ndef push(x):\n    STATE.append(x)\n")

    test_code = (
        "push(2)\n"
        "assert STATE == [1, 2]\n"
        "def test_len():\n"
        "    assert len(STATE) == 2\n"
    )
    res_a = test_exec.run_test_code(mod_a, test_code)
    assert res_a["passed"] is True and res_a["total"] == 2
    assert mod_b.STATE == [1]


def test_run_test_code_handles_multiline_doctest_and_test_failure():
    mod = test_exec.load_submission_module("def add(a, b):\n    return a + b\n")
    tests = (
        ">>> (\n...     add(1, 2)\n... )\n3\n"
        "def test_fail():\n"
        "    assert add(1, 1) == 3\n"
    )
    res = test_exec.run_test_code(mod, tests)
    assert res["passed"] is False
    assert res["total"] == 2
    assert len(res["failures"]) == 1


def test_run_predict_validation_and_user_grading():
    cfg = {
        "answer_mode": "choice",
        "choices": ["A", "B"],
        "correct_choice": 1,
        "expected_exception": "TypeError",
        "expected_output": "",
    }
    snippet = "t = (1, [2])\nt[1] += [3]\n"
    val_res, globs = test_exec.run_predict_snippet(snippet, cfg, user_answer=None)
    assert val_res["correct"] is True and val_res["actual_exception"] == "TypeError"
    assert globs["t"] == (1, [2, 3])

    user_ok, _ = test_exec.run_predict_snippet(snippet, cfg, user_answer="1")
    user_bad, _ = test_exec.run_predict_snippet(snippet, cfg, user_answer="0")
    assert user_ok["correct"] is True and user_bad["correct"] is False


def test_run_predict_exact_output_and_exception_modes():
    out_cfg = {
        "answer_mode": "exact_output",
        "expected_output": "hello world\n",
        "expected_exception": "",
    }
    val_ok, _ = test_exec.run_predict_snippet("print('hello world')", out_cfg, user_answer=None)
    assert val_ok["correct"] is True
    assert val_ok["actual_output"].strip() == "hello world"
    assert val_ok["actual_exception"] is None

    grade_ok, _ = test_exec.run_predict_snippet(
        "print('hello world')", out_cfg, user_answer="  hello world  "
    )
    grade_bad, _ = test_exec.run_predict_snippet(
        "print('hello world')", out_cfg, user_answer="goodbye"
    )
    assert grade_ok["correct"] is True and grade_bad["correct"] is False

    exc_cfg = {
        "answer_mode": "exception",
        "expected_exception": "ZeroDivisionError",
        "expected_output": "",
    }
    val_exc, _ = test_exec.run_predict_snippet("1 / 0", exc_cfg, user_answer=None)
    assert val_exc["correct"] is True and val_exc["actual_exception"] == "ZeroDivisionError"
    grade_exc_ok, _ = test_exec.run_predict_snippet(
        "1 / 0", exc_cfg, user_answer="ZeroDivisionError"
    )
    grade_exc_bad, _ = test_exec.run_predict_snippet("1 / 0", exc_cfg, user_answer="ValueError")
    assert grade_exc_ok["correct"] is True and grade_exc_bad["correct"] is False


def test_run_inspect_script_receives_submission():
    mod = test_exec.load_submission_module("VAL = [10, 20]\n")
    panels = test_exec.run_inspect_script(
        "inspect_kit.emit('memory', inspect_kit.memory({'VAL': submission.VAL}))",
        submission=mod,
    )
    assert panels["memory"][0]["name"] == "VAL"

    # Subsequent inspect runs start with clean panels and accept extra_globals.
    panels2 = test_exec.run_inspect_script(
        "inspect_kit.emit('bytecode', inspect_kit.bytecode(code_str))",
        extra_globals={"code_str": "x = 1 + 2"},
    )
    assert panels2["memory"] is None
    assert len(panels2["bytecode"]["instructions"]) > 0


def test_run_snippet_code_normal_and_expect_error():
    ok = test_exec.run_snippet_code("print('hi')")
    assert ok["passed"] is True and ok["stdout"].strip() == "hi"
    err_ok = test_exec.run_snippet_code("1 + 'a'", expect_error="TypeError")
    assert err_ok["passed"] is True and err_ok["actual_exception"] == "TypeError"
    err_miss = test_exec.run_snippet_code("print(1)", expect_error="TypeError")
    assert err_miss["passed"] is False
    unexp = test_exec.run_snippet_code("1 / 0")
    assert unexp["passed"] is False and unexp["actual_exception"] == "ZeroDivisionError"
