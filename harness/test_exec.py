"""Zero-dependency isolated executors for tests, predictions, inspections, and snippets."""

import ast
import contextlib
import doctest
import importlib.util
import io
import sys
import traceback
import types
from typing import Any

from harness import inspect_kit


class _RecordingDocTestRunner(doctest.DocTestRunner):
    """DocTestRunner that records per-example failures as structured dictionaries."""

    def __init__(self) -> None:
        super().__init__(verbose=False)
        self.failures_list: list[dict[str, str]] = []

    def report_failure(
        self,
        out: Any,
        test: doctest.DocTest,
        example: doctest.Example,
        got: str,
    ) -> None:
        self.failures_list.append(
            {
                "name": f"doctest:{example.lineno + 1}",
                "error": (
                    f"Expected {example.want.rstrip()!r}, got {got.rstrip()!r} "
                    f"for {example.source.strip()!r}"
                ),
            }
        )

    def report_unexpected_exception(
        self,
        out: Any,
        test: doctest.DocTest,
        example: doctest.Example,
        exc_info: tuple[type[BaseException], BaseException, Any],
    ) -> None:
        exc_type, exc_val, _ = exc_info
        self.failures_list.append(
            {
                "name": f"doctest:{example.lineno + 1}",
                "error": (
                    f"Unexpected {exc_type.__name__}: {exc_val} "
                    f"for {example.source.strip()!r}"
                ),
            }
        )


def check_optional_packages(packages: list[str]) -> list[str]:
    """Return the subset of package names that cannot be located in the environment."""
    missing: list[str] = []
    for pkg in packages:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError, ModuleNotFoundError):
            spec = None
        if spec is None:
            missing.append(pkg)
    return missing


def load_submission_module(source: str) -> types.ModuleType:
    """Compile and execute submission source inside a fresh, isolated module."""
    module = types.ModuleType("submission")
    module.__file__ = "<submission>"
    code = compile(source, "<submission>", "exec")
    exec(code, module.__dict__)  # noqa: S102
    return module


def _exec_captured(
    source: str,
    filename: str,
    ns: dict[str, Any],
) -> tuple[str, str, str | None, str | None]:
    """Execute Python source with isolated stdout/stderr capture and exception details."""
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    actual_exception: str | None = None
    error_message: str | None = None
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        try:
            code = compile(source, filename, "exec")
            exec(code, ns)  # noqa: S102
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            actual_exception = type(exc).__name__
            error_message = f"{actual_exception}: {exc}"
    return stdout_buf.getvalue(), stderr_buf.getvalue(), actual_exception, error_message


def _terminate_doctests_before_py_blocks(test_code: str) -> str:
    """Ensure top-level Python test constructs end any preceding doctest output block."""
    py_prefixes = ("def ", "async def ", "class ", "assert ", "@")
    out_lines: list[str] = []
    state = "idle"  # "idle" | "prompt" | "want"
    for line in test_code.splitlines(keepends=True):
        stripped = line.lstrip()
        if line.startswith(">>> ") or (state == "prompt" and line.startswith("... ")):
            state = "prompt"
        elif state in ("prompt", "want"):
            if not stripped:
                state = "idle"
            elif line.startswith(py_prefixes):
                out_lines.append("\n")
                state = "idle"
            else:
                state = "want"
        out_lines.append(line)
    return "".join(out_lines)


def _split_test_code(test_code: str) -> tuple[list[doctest.Example], str]:
    """Separate doctest examples from remaining Python test code."""
    if ">>> " not in test_code:
        return [], test_code
    normalized = _terminate_doctests_before_py_blocks(test_code)
    parsed = doctest.DocTestParser().parse(normalized)
    examples = [part for part in parsed if isinstance(part, doctest.Example)]
    remaining = "".join(part for part in parsed if isinstance(part, str))
    return examples, remaining


def _run_doctest_examples(
    examples: list[doctest.Example],
    globs: dict[str, Any],
) -> tuple[int, list[dict[str, str]]]:
    """Run parsed doctest examples against an isolated copy of module globals."""
    if not examples:
        return 0, []
    test_obj = doctest.DocTest(
        examples=examples,
        globs=dict(globs),
        name="submission_doctests",
        filename="<doctest>",
        lineno=0,
        docstring=None,
    )
    runner = _RecordingDocTestRunner()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = runner.run(test_obj, clear_globs=False)
    return result.attempted, runner.failures_list


def _run_python_tests(
    python_code: str,
    globs: dict[str, Any],
) -> tuple[int, list[dict[str, str]]]:
    """Execute top-level assertions and test_* functions in an isolated namespace."""
    if not python_code.strip():
        return 0, []

    try:
        tree = ast.parse(python_code, filename="<tests>")
    except SyntaxError as exc:
        return 1, [{"name": "<syntax>", "error": f"{type(exc).__name__}: {exc}"}]

    if not tree.body:
        return 0, []

    test_fns = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    has_top_level_assert = any(isinstance(node, ast.Assert) for node in tree.body)
    count_top_level = has_top_level_assert or not test_fns

    ns = dict(globs)
    failures: list[dict[str, str]] = []
    total = 1 if count_top_level else 0

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            exec(compile(tree, "<tests>", "exec"), ns)  # noqa: S102
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            if not count_top_level:
                total += 1
            failures.append(
                {
                    "name": "<top_level>",
                    "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                }
            )
            return total, failures

        for fn_name in test_fns:
            total += 1
            try:
                ns[fn_name]()
            except (Exception, SystemExit) as exc:  # noqa: BLE001
                failures.append(
                    {
                        "name": fn_name,
                        "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                    }
                )

    return total, failures


def run_test_code(module: types.ModuleType, test_code: str) -> dict[str, Any]:
    """Run doctests and Python test functions/assertions against a submission module."""
    examples, remaining_code = _split_test_code(test_code)
    doc_total, doc_failures = _run_doctest_examples(examples, module.__dict__)
    py_total, py_failures = _run_python_tests(remaining_code, module.__dict__)
    failures = doc_failures + py_failures
    return {
        "passed": len(failures) == 0,
        "total": doc_total + py_total,
        "failures": failures,
    }


def run_predict_snippet(
    snippet: str,
    predict_cfg: dict[str, Any],
    user_answer: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute a prediction snippet and validate config or grade a user answer."""
    snippet_globals: dict[str, Any] = {"__name__": "__predict__"}
    actual_output, actual_stderr, actual_exception, _ = _exec_captured(
        snippet, "<predict>", snippet_globals
    )

    answer_mode = str(predict_cfg.get("answer_mode", "exact_output"))
    expected_exception = predict_cfg.get("expected_exception") or ""
    expected_output = predict_cfg.get("expected_output") or ""

    if user_answer is None:
        exception_ok = (
            actual_exception == expected_exception
            if expected_exception
            else actual_exception is None
        )
        output_ok = (
            actual_output.strip() == str(expected_output).strip()
            if answer_mode == "exact_output"
            else True
        )
        correct = exception_ok and output_ok
    elif answer_mode == "choice":
        correct = user_answer.strip() == str(predict_cfg.get("correct_choice", ""))
    elif answer_mode == "exact_output":
        correct = (
            actual_exception is None
            and user_answer.strip() == actual_output.strip()
        )
    elif answer_mode == "exception":
        correct = (
            actual_exception is not None
            and user_answer.strip() == actual_exception
        )
    else:
        correct = False

    result = {
        "correct": correct,
        "actual_output": actual_output,
        "actual_stderr": actual_stderr,
        "actual_exception": actual_exception,
        "answer_mode": answer_mode,
    }
    return result, snippet_globals


def run_inspect_script(
    script: str,
    submission: types.ModuleType | None = None,
    extra_globals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute an inspection script with inspect_kit injected and return emitted panels."""
    sys.modules["inspect_kit"] = inspect_kit
    inspect_kit.reset_panels()
    ns: dict[str, Any] = {
        "__name__": "__inspect__",
        "inspect_kit": inspect_kit,
    }
    if submission is not None:
        ns["submission"] = submission
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(script, "<inspect_script>", "exec"), ns)  # noqa: S102
    return inspect_kit.collect_panels()


def run_snippet_code(source: str, expect_error: str | None = None) -> dict[str, Any]:
    """Execute a standalone Python snippet and verify expected output or exception."""
    ns: dict[str, Any] = {"__name__": "__main__"}
    stdout, stderr, actual_exception, error_message = _exec_captured(
        source, "<snippet>", ns
    )
    if expect_error:
        passed = actual_exception == expect_error
        error = (
            None
            if passed
            else (
                error_message
                if actual_exception is not None
                else f"Expected {expect_error}, but no exception was raised"
            )
        )
    else:
        passed = actual_exception is None
        error = None if passed else error_message

    return {
        "passed": passed,
        "stdout": stdout,
        "stderr": stderr,
        "actual_exception": actual_exception,
        "error": error,
    }
