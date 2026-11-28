import json
import subprocess
import sys
import tomllib
from pathlib import Path

RUNNER = [sys.executable, "harness/runner.py"]
RUNNER_MODULE = [sys.executable, "-m", "harness.runner"]

LOCKED_KEYS = {
    "schema_version",
    "mode",
    "passed",
    "python_version",
    "duration_ms",
    "missing_optional_packages",
    "ast_check",
    "test_results",
    "predict_result",
    "inspect_panels",
    "stdout",
    "stderr",
    "error",
}


def _run(args: list[str], runner: list[str] = RUNNER) -> dict:
    proc = subprocess.run(runner + args, capture_output=True, text=True, check=False)
    payload = json.loads(proc.stdout)
    assert set(payload.keys()) == LOCKED_KEYS
    assert payload["schema_version"] == 1
    return payload


def test_runner_drill_pass_and_starter_fail(tmp_path):
    drill = Path(
        "examples/sample-python-pack/chapters/ch01-sample-basics/drills/02-refactor-squares.toml"
    )
    drill_data = tomllib.loads(drill.read_text(encoding="utf-8"))

    sub_ok = tmp_path / "ok.py"
    sub_ok.write_text("def squares(n):\n    return [x * x for x in range(n)]\n", encoding="utf-8")
    res = _run(["--mode", "drill", "--drill", str(drill), "--submission", str(sub_ok)])
    assert res["mode"] == "drill"
    assert res["passed"] is True
    assert res["ast_check"]["passed"] is True
    assert res["test_results"]["passed"] is True
    assert res["error"] is None

    sub_starter = tmp_path / "starter.py"
    sub_starter.write_text(drill_data["code"]["starter_code"], encoding="utf-8")
    res_starter = _run(
        ["--mode", "drill", "--drill", str(drill), "--submission", str(sub_starter)]
    )
    assert res_starter["passed"] is False
    assert res_starter["ast_check"]["passed"] is False
    assert len(res_starter["ast_check"]["violations"]) >= 1

    box_drill = Path(
        "examples/sample-python-pack/chapters/ch01-sample-basics/drills/01-implement-box.toml"
    )
    box_data = tomllib.loads(box_drill.read_text(encoding="utf-8"))
    box_ok = tmp_path / "box_ok.py"
    box_ok.write_text(box_data["code"]["solution_code"], encoding="utf-8")
    res_box = _run(["--mode", "drill", "--drill", str(box_drill), "--submission", str(box_ok)])
    assert res_box["passed"] is True
    assert res_box["test_results"]["total"] == 6
    assert [e["name"] for e in res_box["inspect_panels"]["memory"]] == ["b1", "b2"]


def test_runner_drill_json_fallback_for_python_310(tmp_path):
    drill_json = tmp_path / "drill.json"
    drill_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "meta": {"id": "d1", "archetype": "implement", "optional_packages": []},
                "code": {"test_code": ">>> add(1, 2)\n3\n"},
            }
        ),
        encoding="utf-8",
    )
    sub = tmp_path / "sub.py"
    sub.write_text("def add(a, b): return a + b\n", encoding="utf-8")
    res = _run(
        ["--mode", "drill", "--drill-json", str(drill_json), "--submission", str(sub)],
        runner=RUNNER_MODULE,
    )
    assert res["passed"] is True
    assert res["test_results"]["total"] == 1


def test_runner_predict_validation_and_user_grading():
    drill = Path(
        "examples/sample-python-pack/chapters/ch01-sample-basics/drills/03-predict-aliasing.toml"
    )

    val_res = _run(["--mode", "predict", "--drill", str(drill)])
    assert val_res["mode"] == "predict"
    assert val_res["passed"] is True
    assert val_res["predict_result"]["correct"] is True
    assert val_res["predict_result"]["actual_exception"] == "TypeError"
    assert val_res["inspect_panels"]["bytecode"] is not None
    assert len(val_res["inspect_panels"]["bytecode"]["instructions"]) > 0

    ok_res = _run(["--mode", "predict", "--drill", str(drill), "--answer", "1"])
    assert ok_res["passed"] is True
    assert ok_res["predict_result"]["correct"] is True

    bad_res = _run(["--mode", "predict", "--drill", str(drill), "--answer", "0"])
    assert bad_res["passed"] is False
    assert bad_res["predict_result"]["correct"] is False


def test_runner_inspect_with_submission(tmp_path):
    drill = Path(
        "examples/sample-python-pack/chapters/ch01-sample-basics/drills/01-implement-box.toml"
    )
    drill_data = tomllib.loads(drill.read_text(encoding="utf-8"))

    sub = tmp_path / "box_solution.py"
    sub.write_text(drill_data["code"]["solution_code"], encoding="utf-8")

    res = _run(["--mode", "inspect", "--drill", str(drill), "--submission", str(sub)])
    assert res["mode"] == "inspect"
    assert res["passed"] is True
    mem = res["inspect_panels"]["memory"]
    assert isinstance(mem, list)
    names = [entry["name"] for entry in mem]
    assert names == ["b1", "b2"]
    assert mem[0]["shared_with"] == []

    res_mod = _run(
        ["--mode", "inspect", "--drill", str(drill), "--submission", str(sub)],
        runner=RUNNER_MODULE,
    )
    assert res_mod["passed"] is True
    assert [e["name"] for e in res_mod["inspect_panels"]["memory"]] == ["b1", "b2"]


def test_runner_snippet_expect_error(tmp_path):
    sub = tmp_path / "err.py"
    sub.write_text("t = (1, [2])\nt[1] += [3]\n", encoding="utf-8")

    ok = _run(["--mode", "snippet", "--submission", str(sub), "--expect-error", "TypeError"])
    assert ok["mode"] == "snippet"
    assert ok["passed"] is True
    assert ok["error"] is None

    wrong = _run(["--mode", "snippet", "--submission", str(sub), "--expect-error", "ValueError"])
    assert wrong["passed"] is False
    assert "TypeError" in (wrong["error"] or "")


def test_runner_timeout_kills_infinite_loop(tmp_path):  # Review Focus #1
    sub = tmp_path / "hang.py"
    sub.write_text("while True:\n    pass\n", encoding="utf-8")
    res = _run(["--mode", "snippet", "--submission", str(sub), "--timeout", "0.5"])
    assert res["passed"] is False
    assert "timed out" in (res["error"] or "").lower()


def test_runner_stdout_purity_on_print_and_sys_exit(tmp_path):  # Review Focus #2
    sub = tmp_path / "noisy.py"
    sub.write_text("import sys\nprint('NOISE_LINE')\nsys.exit(0)\n", encoding="utf-8")
    res = _run(["--mode", "snippet", "--submission", str(sub)])
    assert res["passed"] is False
    assert "NOISE_LINE" in res["stdout"]
    assert "SystemExit" in (res["error"] or "")

    drill = Path(
        "examples/sample-python-pack/chapters/ch01-sample-basics/drills/01-implement-box.toml"
    )
    drill_res = _run(["--mode", "drill", "--drill", str(drill), "--submission", str(sub)])
    assert drill_res["passed"] is False
    assert "NOISE_LINE" in drill_res["stdout"]
    assert "SystemExit" in (drill_res["error"] or "")


def test_runner_missing_optional_package_reports_cleanly(tmp_path):  # Review Focus #5
    sub = tmp_path / "opt.py"
    sub.write_text("import nonexistent_optional_pkg_777\n", encoding="utf-8")
    res = _run(
        [
            "--mode",
            "snippet",
            "--submission",
            str(sub),
            "--requires",
            "nonexistent_optional_pkg_777",
        ]
    )
    assert res["passed"] is False
    assert res["missing_optional_packages"] == ["nonexistent_optional_pkg_777"]
