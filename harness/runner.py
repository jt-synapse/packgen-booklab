"""Zero-dependency isolated CLI entrypoint for the verification harness."""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from harness import ast_checker, test_exec


def _base_payload(mode: str) -> dict[str, Any]:
    """Return a default v1 harness JSON payload with all 13 locked keys."""
    return {
        "schema_version": 1,
        "mode": mode,
        "passed": False,
        "python_version": sys.version.split()[0],
        "duration_ms": 0,
        "missing_optional_packages": [],
        "ast_check": None,
        "test_results": None,
        "predict_result": None,
        "inspect_panels": None,
        "stdout": "",
        "stderr": "",
        "error": None,
    }


def _parse_requires(raw: str | None) -> list[str]:
    """Parse a comma-separated package requirement list."""
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _merge_packages(drill_packages: list[str], cli_packages: list[str]) -> list[str]:
    """Merge optional package lists while preserving order and removing duplicates."""
    merged: list[str] = []
    seen: set[str] = set()
    for pkg in [*drill_packages, *cli_packages]:
        if pkg and pkg not in seen:
            seen.add(pkg)
            merged.append(pkg)
    return merged


def _load_drill_data(drill_path: str | None, drill_json_path: str | None) -> dict[str, Any]:
    """Load a drill definition from TOML (--drill) or JSON (--drill-json)."""
    if drill_path and drill_json_path:
        raise ValueError("Specify at most one of --drill or --drill-json")
    if not drill_path and not drill_json_path:
        raise ValueError("--drill or --drill-json is required for this mode")

    if drill_json_path:
        return json.loads(Path(drill_json_path).read_text(encoding="utf-8"))

    try:
        import tomllib
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "tomllib requires Python 3.11+; pass --drill-json instead of --drill"
        ) from exc
    return tomllib.loads(Path(drill_path).read_text(encoding="utf-8"))  # type: ignore[arg-type]


def _check_missing_packages(
    drill: dict[str, Any] | None,
    cli_requires: str | None,
    payload: dict[str, Any],
) -> bool:
    """Check required optional packages and record any missing ones on payload."""
    drill_pkgs = list((drill or {}).get("meta", {}).get("optional_packages") or [])
    required = _merge_packages(drill_pkgs, _parse_requires(cli_requires))
    missing = test_exec.check_optional_packages(required)
    payload["missing_optional_packages"] = missing
    if missing:
        payload["passed"] = False
        payload["error"] = f"Missing optional packages: {', '.join(missing)}"
        return True
    return False


def _expected_predict_value(predict_cfg: dict[str, Any]) -> Any:
    """Extract the canonical expected value from a [predict] configuration."""
    answer_mode = str(predict_cfg.get("answer_mode", "exact_output"))
    if answer_mode == "choice":
        return str(predict_cfg.get("correct_choice", ""))
    if answer_mode == "exception":
        return predict_cfg.get("expected_exception") or ""
    return predict_cfg.get("expected_output") or ""


def _execute_drill(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    """Execute AST checks, doctests/tests, and optional inspect script for a drill."""
    if not args.submission:
        raise ValueError("--submission is required for --mode drill")
    drill = _load_drill_data(args.drill, args.drill_json)
    if _check_missing_packages(drill, args.requires, payload):
        return

    source = Path(args.submission).read_text(encoding="utf-8")
    ast_check = ast_checker.check_ast_rules(source, drill.get("ast_rules"))
    payload["ast_check"] = ast_check

    module = test_exec.load_submission_module(source)
    test_code = (drill.get("code") or {}).get("test_code", "")
    test_results = test_exec.run_test_code(module, test_code)
    payload["test_results"] = test_results

    inspect_script = (drill.get("inspect") or {}).get("script")
    if inspect_script:
        payload["inspect_panels"] = test_exec.run_inspect_script(
            inspect_script,
            submission=module,
        )

    payload["passed"] = bool(ast_check["passed"] and test_results["passed"])


def _execute_predict(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    """Validate or grade a [predict] drill and run its optional [inspect].script."""
    drill = _load_drill_data(args.drill, args.drill_json)
    if _check_missing_packages(drill, args.requires, payload):
        return

    predict_cfg = drill.get("predict") or {}
    snippet = predict_cfg.get("snippet")
    if not snippet:
        raise ValueError("Drill has no [predict].snippet")

    predict_result, snippet_globals = test_exec.run_predict_snippet(
        snippet,
        predict_cfg,
        user_answer=args.answer,
    )
    predict_result["user_answer"] = args.answer
    predict_result["expected"] = _expected_predict_value(predict_cfg)
    payload["predict_result"] = predict_result
    payload["stdout"] = predict_result.get("actual_output", "")
    payload["stderr"] = predict_result.get("actual_stderr", "")

    inspect_script = (drill.get("inspect") or {}).get("script")
    if inspect_script:
        extra_globals = {
            k: v
            for k, v in snippet_globals.items()
            if k not in ("__name__", "__builtins__")
        }
        payload["inspect_panels"] = test_exec.run_inspect_script(
            inspect_script,
            extra_globals=extra_globals,
        )

    payload["passed"] = bool(predict_result["correct"])


def _execute_inspect(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    """Run a drill's [inspect].script with optional submission module."""
    drill = _load_drill_data(args.drill, args.drill_json)
    if _check_missing_packages(drill, args.requires, payload):
        return

    inspect_script = (drill.get("inspect") or {}).get("script")
    if not inspect_script:
        raise ValueError("Drill has no [inspect].script")

    module = None
    if args.submission:
        source = Path(args.submission).read_text(encoding="utf-8")
        module = test_exec.load_submission_module(source)

    payload["inspect_panels"] = test_exec.run_inspect_script(
        inspect_script,
        submission=module,
    )
    payload["passed"] = True


def _execute_snippet(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    """Execute a standalone lesson snippet with optional expected exception."""
    if not args.submission:
        raise ValueError("--submission is required for --mode snippet")
    if _check_missing_packages(None, args.requires, payload):
        return

    source = Path(args.submission).read_text(encoding="utf-8")
    res = test_exec.run_snippet_code(source, expect_error=args.expect_error)
    payload["passed"] = bool(res["passed"])
    payload["stdout"] = res["stdout"]
    payload["stderr"] = res["stderr"]
    payload["error"] = res["error"]


_MODE_HANDLERS = {
    "drill": _execute_drill,
    "predict": _execute_predict,
    "inspect": _execute_inspect,
    "snippet": _execute_snippet,
}


def _run_worker(args: argparse.Namespace) -> int:
    """Execute the requested harness mode inside the isolated worker process."""
    if not args._result_file:
        raise ValueError("--_result-file is required in worker mode")

    result_path = Path(args._result_file)
    payload = _base_payload(args.mode)
    start = time.perf_counter()
    worker_stdout = io.StringIO()
    worker_stderr = io.StringIO()

    with contextlib.redirect_stdout(worker_stdout), contextlib.redirect_stderr(worker_stderr):
        try:
            _MODE_HANDLERS[args.mode](args, payload)
        except BaseException as exc:  # noqa: BLE001
            payload["passed"] = False
            payload["error"] = f"{type(exc).__name__}: {exc}"

    payload["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)

    captured_out = worker_stdout.getvalue()
    captured_err = worker_stderr.getvalue()
    if captured_out:
        payload["stdout"] = f"{payload['stdout']}{captured_out}"
    if captured_err:
        payload["stderr"] = f"{payload['stderr']}{captured_err}"

    try:
        serialized = json.dumps(payload)
    except TypeError as exc:
        fallback = _base_payload(args.mode)
        fallback["duration_ms"] = payload["duration_ms"]
        fallback["stdout"] = payload["stdout"]
        fallback["stderr"] = payload["stderr"]
        fallback["error"] = f"SerializationError: {exc}"
        serialized = json.dumps(fallback)

    result_path.write_text(serialized, encoding="utf-8")
    return 0


def _resolve_optional_path(path_str: str | None) -> str | None:
    """Resolve a CLI file path to an absolute string before changing cwd to tmpdir."""
    if path_str is None:
        return None
    return str(Path(path_str).resolve())


def _decode_output(data: str | bytes | None) -> str:
    """Normalize subprocess stdout/stderr (which may be bytes on TimeoutExpired)."""
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _run_parent(args: argparse.Namespace) -> int:
    """Spawn the isolated worker subprocess with timeout and emit a single JSON object."""
    start = time.perf_counter()
    payload = _base_payload(args.mode)

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{_REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_REPO_ROOT)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        result_file = Path(tmpdir) / "result.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker",
            "--_result-file",
            str(result_file),
            "--mode",
            args.mode,
        ]
        for flag, value in (
            ("--drill", _resolve_optional_path(args.drill)),
            ("--drill-json", _resolve_optional_path(args.drill_json)),
            ("--submission", _resolve_optional_path(args.submission)),
            ("--answer", args.answer),
            ("--requires", args.requires),
            ("--expect-error", args.expect_error),
        ):
            if value is not None:
                cmd.extend([flag, value])

        try:
            proc = subprocess.run(
                cmd,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            payload["passed"] = False
            payload["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
            payload["stdout"] = _decode_output(exc.stdout)
            payload["stderr"] = _decode_output(exc.stderr)
            payload["error"] = f"Execution timed out after {args.timeout}s"
        else:
            if result_file.exists():
                payload = json.loads(result_file.read_text(encoding="utf-8"))
                if proc.stdout:
                    payload["stdout"] = f"{payload.get('stdout', '')}{proc.stdout}"
                if proc.stderr:
                    payload["stderr"] = f"{payload.get('stderr', '')}{proc.stderr}"
            else:
                payload["passed"] = False
                payload["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
                payload["stdout"] = proc.stdout or ""
                payload["stderr"] = proc.stderr or ""
                payload["error"] = (
                    f"Worker exited with code {proc.returncode} without producing result"
                )

    sys.stdout.write(json.dumps(payload) + "\n")
    return 0 if payload.get("passed") else 1


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for the verification harness."""
    parser = argparse.ArgumentParser(description="Zero-dependency verification harness runner.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("drill", "predict", "inspect", "snippet"),
        help="Execution and grading mode.",
    )
    parser.add_argument("--drill", default=None, help="Path to drill TOML file.")
    parser.add_argument("--drill-json", default=None, help="Path to pre-parsed drill JSON file.")
    parser.add_argument(
        "--submission",
        default=None,
        help="Path to Python submission or snippet file.",
    )
    parser.add_argument("--answer", default=None, help="User answer for predict mode.")
    parser.add_argument(
        "--requires",
        default=None,
        help="Comma-separated list of required optional packages.",
    )
    parser.add_argument(
        "--expect-error",
        default=None,
        help="Expected exception class name for snippet mode.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Hard subprocess timeout in seconds (default: 5.0).",
    )
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_result-file", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for harness.runner."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args._worker:
        return _run_worker(args)
    return _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
