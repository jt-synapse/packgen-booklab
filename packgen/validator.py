"""PythonVerifier (Verifier protocol) and offline curriculum pack validator."""

import json
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from packgen.profiles.base import Verifier
from packgen.schemas import BookMeta, ChapterMeta, DrillSpec, HarnessResult
from packgen.serializer import parse_runnable_snippets

RUNNER_PATH = Path(__file__).resolve().parent.parent / "harness" / "runner.py"


class SnippetValidationItem(BaseModel):
    """Validation outcome for a single runnable snippet in a chapter's lesson.md."""

    id: str
    status: Literal["passed", "failed", "skipped_optional"]
    requires: list[str] = Field(default_factory=list)
    expect_error: str | None = None
    missing_optional_packages: list[str] = Field(default_factory=list)
    error: str | None = None
    result: HarnessResult | None = None


class DrillValidationItem(BaseModel):
    """Validation outcome for a single curriculum drill TOML file."""

    filename: str
    id: str | None = None
    archetype: Literal["implement", "refactor", "predict"] | None = None
    status: Literal["passed", "failed", "skipped_optional"]
    solution_passed: bool | None = None
    starter_failed: bool | None = None
    inspect_ok: bool | None = None
    missing_optional_packages: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    solution_result: HarnessResult | None = None
    starter_result: HarnessResult | None = None


class ChapterValidationReport(BaseModel):
    """Aggregated validation outcome for a single chapter directory."""

    chapter_dir: str
    chapter_id: str | None = None
    number: int | None = None
    title: str | None = None
    passed: bool
    skipped_optional_count: int = 0
    snippets: list[SnippetValidationItem] = Field(default_factory=list)
    drills: list[DrillValidationItem] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class PackValidationReport(BaseModel):
    """Aggregated offline validation report for an entire curriculum pack."""

    pack_dir: str
    book_id: str | None = None
    passed: bool
    skipped_optional_count: int = 0
    chapters: list[ChapterValidationReport] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class PythonVerifier:
    """Concrete Verifier invoking harness/runner.py in an isolated subprocess."""

    def __init__(self, runner_path: Path = RUNNER_PATH) -> None:
        self.runner_path = Path(runner_path)

    def _invoke_harness(
        self,
        cmd: list[str],
        mode: Literal["drill", "predict", "inspect", "snippet"],
        timeout_s: float,
    ) -> HarnessResult:
        """Execute harness/runner.py and parse its JSON payload into HarnessResult."""
        outer_timeout = max(timeout_s + 5.0, timeout_s * 2.0)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=outer_timeout,
            )
        except subprocess.TimeoutExpired:
            return HarnessResult(
                mode=mode,
                passed=False,
                python_version="unknown",
                duration_ms=round(timeout_s * 1000, 2),
                error=f"Harness subprocess timed out after {outer_timeout}s",
            )
        except OSError as exc:
            return HarnessResult(
                mode=mode,
                passed=False,
                python_version="unknown",
                duration_ms=0.0,
                error=f"Failed to invoke runtime {cmd[0]!r}: {exc}",
            )

        raw_stdout = (proc.stdout or "").strip()
        if not raw_stdout:
            return HarnessResult(
                mode=mode,
                passed=False,
                python_version="unknown",
                duration_ms=0.0,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                error=f"Harness exited with code {proc.returncode} and produced empty output",
            )

        try:
            payload = json.loads(raw_stdout)
            return HarnessResult.model_validate(payload)
        except (json.JSONDecodeError, ValueError) as exc:
            return HarnessResult(
                mode=mode,
                passed=False,
                python_version="unknown",
                duration_ms=0.0,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                error=f"Invalid harness JSON output: {exc}",
            )

    def verify_drill(
        self,
        drill: DrillSpec,
        mode: Literal["solution", "starter", "predict"],
        runtime_bin: str = sys.executable,
        timeout_s: float = 5.0,
    ) -> HarnessResult:
        """Verify a drill in solution, starter, or predict validation mode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            drill_json_path = tmp_path / "drill.json"
            drill_json_path.write_text(
                json.dumps(drill.model_dump(exclude_none=True)),
                encoding="utf-8",
            )

            if mode in ("solution", "starter"):
                if drill.code is None:
                    raise ValueError(
                        f"Drill {drill.meta.id!r} requires [code] for mode {mode!r}"
                    )
                code = (
                    drill.code.solution_code if mode == "solution" else drill.code.starter_code
                )
                sub_path = tmp_path / "submission.py"
                sub_path.write_text(code, encoding="utf-8")
                cmd = [
                    runtime_bin,
                    str(self.runner_path),
                    "--mode",
                    "drill",
                    "--drill-json",
                    str(drill_json_path),
                    "--submission",
                    str(sub_path),
                    "--timeout",
                    str(timeout_s),
                ]
                return self._invoke_harness(cmd, "drill", timeout_s)

            if mode == "predict":
                if drill.predict is None:
                    raise ValueError(
                        f"Drill {drill.meta.id!r} requires [predict] for mode 'predict'"
                    )
                cmd = [
                    runtime_bin,
                    str(self.runner_path),
                    "--mode",
                    "predict",
                    "--drill-json",
                    str(drill_json_path),
                    "--timeout",
                    str(timeout_s),
                ]
                return self._invoke_harness(cmd, "predict", timeout_s)

        raise ValueError(f"Unsupported verify_drill mode: {mode!r}")

    def verify_snippet(
        self,
        code: str,
        requires: list[str],
        expect_error: str | None,
        runtime_bin: str = sys.executable,
        timeout_s: float = 5.0,
    ) -> HarnessResult:
        """Verify a standalone runnable lesson snippet."""
        with tempfile.TemporaryDirectory() as tmpdir:
            snippet_path = Path(tmpdir) / "snippet.py"
            snippet_path.write_text(code, encoding="utf-8")
            cmd = [
                runtime_bin,
                str(self.runner_path),
                "--mode",
                "snippet",
                "--submission",
                str(snippet_path),
                "--timeout",
                str(timeout_s),
            ]
            if requires:
                cmd.extend(["--requires", ",".join(requires)])
            if expect_error:
                cmd.extend(["--expect-error", expect_error])
            return self._invoke_harness(cmd, "snippet", timeout_s)


def _has_non_empty_panel(inspect_panels: dict[str, Any] | None) -> bool:
    """Return True if at least one inspector panel entry is non-null and non-empty."""
    if not inspect_panels:
        return False
    return any(
        value is not None
        and (not isinstance(value, (dict, list, str, tuple, set)) or len(value) > 0)
        for value in inspect_panels.values()
    )


def _summarize_failure(label: str, res: HarnessResult) -> str:
    """Build a concise diagnostic message explaining why a HarnessResult failed."""
    details: list[str] = []
    if res.error:
        details.append(res.error)
    if res.ast_check and not res.ast_check.passed:
        details.append("AST violations: " + "; ".join(res.ast_check.violations))
    if res.test_results and not res.test_results.passed:
        failures = ", ".join(f"{f.name}: {f.error}" for f in res.test_results.failures)
        details.append(f"test failures: {failures}")
    if res.predict_result and not res.predict_result.correct:
        pr = res.predict_result
        details.append(
            f"predict mismatch (actual_output={pr.actual_output!r}, "
            f"actual_exception={pr.actual_exception!r}, expected={pr.expected!r})"
        )
    detail_text = "; ".join(details) if details else "verification failed"
    return f"{label}: {detail_text}"


def _validate_chapter_snippets(
    chapter_dir_name: str,
    lesson_path: Path,
    verifier: Verifier,
    python_bin: str,
    timeout_s: float,
    strict_optional: bool,
) -> tuple[list[SnippetValidationItem], list[str], int]:
    """Parse and run all runnable Python fences in a chapter's lesson.md."""
    if not lesson_path.is_file():
        return [], [], 0

    try:
        snippets = parse_runnable_snippets(lesson_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], [f"{chapter_dir_name}/lesson.md: {exc}"], 0

    items: list[SnippetValidationItem] = []
    errors: list[str] = []
    skipped_count = 0

    for snippet in snippets:
        res = verifier.verify_snippet(
            code=snippet.code,
            requires=snippet.requires,
            expect_error=snippet.expect_error,
            runtime_bin=python_bin,
            timeout_s=timeout_s,
        )
        if res.missing_optional_packages:
            skipped_count += 1
            items.append(
                SnippetValidationItem(
                    id=snippet.id,
                    status="skipped_optional",
                    requires=snippet.requires,
                    expect_error=snippet.expect_error,
                    missing_optional_packages=res.missing_optional_packages,
                    error=res.error,
                    result=res,
                )
            )
            if strict_optional:
                errors.append(
                    f"{chapter_dir_name}/lesson.md#{snippet.id}: "
                    f"missing optional packages {', '.join(res.missing_optional_packages)}"
                )
        elif not res.passed:
            err_msg = _summarize_failure(f"{chapter_dir_name}/lesson.md#{snippet.id}", res)
            items.append(
                SnippetValidationItem(
                    id=snippet.id,
                    status="failed",
                    requires=snippet.requires,
                    expect_error=snippet.expect_error,
                    error=err_msg,
                    result=res,
                )
            )
            errors.append(err_msg)
        else:
            items.append(
                SnippetValidationItem(
                    id=snippet.id,
                    status="passed",
                    requires=snippet.requires,
                    expect_error=snippet.expect_error,
                    result=res,
                )
            )

    return items, errors, skipped_count


def _validate_chapter_drill(
    chapter_dir_name: str,
    drill_filename: str,
    drill_path: Path,
    verifier: Verifier,
    python_bin: str,
    timeout_s: float,
    strict_optional: bool,
) -> tuple[DrillValidationItem, int]:
    """Load and validate a single drill TOML file according to its archetype."""
    label = f"{chapter_dir_name}/drills/{drill_filename}"
    if not drill_path.is_file():
        err = f"{label}: drill file not found"
        return DrillValidationItem(filename=drill_filename, status="failed", errors=[err]), 0

    try:
        raw = tomllib.loads(drill_path.read_text(encoding="utf-8"))
        drill = DrillSpec.model_validate(raw)
    except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
        err = f"{label}: invalid drill TOML/schema: {exc}"
        return DrillValidationItem(filename=drill_filename, status="failed", errors=[err]), 0

    archetype = drill.meta.archetype
    primary_mode: Literal["solution", "predict"] = (
        "predict" if archetype == "predict" else "solution"
    )
    primary_res = verifier.verify_drill(
        drill, primary_mode, runtime_bin=python_bin, timeout_s=timeout_s
    )

    if primary_res.missing_optional_packages:
        missing = primary_res.missing_optional_packages
        errors = (
            [f"{label}: missing optional packages {', '.join(missing)}"]
            if strict_optional
            else []
        )
        return (
            DrillValidationItem(
                filename=drill_filename,
                id=drill.meta.id,
                archetype=archetype,
                status="skipped_optional",
                missing_optional_packages=missing,
                errors=errors,
                solution_result=primary_res,
            ),
            1,
        )

    drill_errors: list[str] = []
    if not primary_res.passed:
        drill_errors.append(_summarize_failure(f"{label} ({primary_mode})", primary_res))

    has_zero_tests = archetype in ("implement", "refactor") and (
        primary_res.test_results is None or primary_res.test_results.total <= 0
    )
    if has_zero_tests:
        drill_errors.append(
            f"{label}: solution_code executed 0 tests; code.test_code must contain "
            "at least one doctest, assert, or test_* function"
        )

    inspect_ok: bool | None = None
    if drill.inspect is not None:
        inspect_ok = _has_non_empty_panel(primary_res.inspect_panels)
        if not inspect_ok:
            drill_errors.append(
                f"{label}: [inspect] script produced no non-empty inspect_panels"
            )

    starter_res: HarnessResult | None = None
    starter_failed: bool | None = None
    if archetype in ("implement", "refactor"):
        starter_res = verifier.verify_drill(
            drill, "starter", runtime_bin=python_bin, timeout_s=timeout_s
        )
        starter_failed = not starter_res.passed
        if not starter_failed:
            drill_errors.append(f"{label}: starter code unexpectedly passed verification")

    status: Literal["passed", "failed"] = "passed" if not drill_errors else "failed"
    return (
        DrillValidationItem(
            filename=drill_filename,
            id=drill.meta.id,
            archetype=archetype,
            status=status,
            solution_passed=primary_res.passed and not has_zero_tests,
            starter_failed=starter_failed,
            inspect_ok=inspect_ok,
            errors=drill_errors,
            solution_result=primary_res,
            starter_result=starter_res,
        ),
        0,
    )


def validate_pack(
    pack_dir: Path,
    chapters: set[int] | None = None,
    python_bin: str = sys.executable,
    timeout_s: float = 5.0,
    strict_optional: bool = False,
    verifier: Verifier | None = None,
) -> PackValidationReport:
    """Validate book.toml, chapter.toml files, lesson snippets, and drills offline."""
    pack_path = Path(pack_dir)
    active_verifier: Verifier = verifier if verifier is not None else PythonVerifier()

    book_toml_path = pack_path / "book.toml"
    if not book_toml_path.is_file():
        return PackValidationReport(
            pack_dir=str(pack_path),
            passed=False,
            errors=[f"Missing book.toml at {book_toml_path}"],
        )

    try:
        book_meta = BookMeta.model_validate(
            tomllib.loads(book_toml_path.read_text(encoding="utf-8"))
        )
    except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
        return PackValidationReport(
            pack_dir=str(pack_path),
            passed=False,
            errors=[f"Invalid book.toml: {exc}"],
        )

    pack_errors: list[str] = []
    chapter_reports: list[ChapterValidationReport] = []
    total_skipped_optional = 0

    for chapter_dir_name in book_meta.chapters:
        chapter_path = pack_path / "chapters" / chapter_dir_name
        chapter_toml_path = chapter_path / "chapter.toml"
        if not chapter_toml_path.is_file():
            err = f"{chapter_dir_name}: missing chapter.toml"
            pack_errors.append(err)
            chapter_reports.append(
                ChapterValidationReport(
                    chapter_dir=chapter_dir_name,
                    passed=False,
                    errors=[err],
                )
            )
            continue

        try:
            chapter_meta = ChapterMeta.model_validate(
                tomllib.loads(chapter_toml_path.read_text(encoding="utf-8"))
            )
        except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
            err = f"{chapter_dir_name}/chapter.toml: invalid TOML/schema: {exc}"
            pack_errors.append(err)
            chapter_reports.append(
                ChapterValidationReport(
                    chapter_dir=chapter_dir_name,
                    passed=False,
                    errors=[err],
                )
            )
            continue

        if chapters is not None and chapter_meta.number not in chapters:
            continue

        snippet_items, snippet_errors, snippet_skipped = _validate_chapter_snippets(
            chapter_dir_name=chapter_dir_name,
            lesson_path=chapter_path / "lesson.md",
            verifier=active_verifier,
            python_bin=python_bin,
            timeout_s=timeout_s,
            strict_optional=strict_optional,
        )

        drill_items: list[DrillValidationItem] = []
        drill_errors: list[str] = []
        drill_skipped = 0
        for drill_filename in chapter_meta.drills:
            item, skipped = _validate_chapter_drill(
                chapter_dir_name=chapter_dir_name,
                drill_filename=drill_filename,
                drill_path=chapter_path / "drills" / drill_filename,
                verifier=active_verifier,
                python_bin=python_bin,
                timeout_s=timeout_s,
                strict_optional=strict_optional,
            )
            drill_items.append(item)
            drill_skipped += skipped
            drill_errors.extend(item.errors)

        chapter_errors = snippet_errors + drill_errors
        chapter_skipped = snippet_skipped + drill_skipped
        total_skipped_optional += chapter_skipped
        pack_errors.extend(chapter_errors)

        chapter_reports.append(
            ChapterValidationReport(
                chapter_dir=chapter_dir_name,
                chapter_id=chapter_meta.id,
                number=chapter_meta.number,
                title=chapter_meta.title,
                passed=len(chapter_errors) == 0,
                skipped_optional_count=chapter_skipped,
                snippets=snippet_items,
                drills=drill_items,
                errors=chapter_errors,
            )
        )

    if chapters is not None and not chapter_reports and not pack_errors:
        pack_errors.append(f"No chapters matched filter {sorted(chapters)}")

    return PackValidationReport(
        pack_dir=str(pack_path),
        book_id=book_meta.id,
        passed=len(pack_errors) == 0,
        skipped_optional_count=total_skipped_optional,
        chapters=chapter_reports,
        errors=pack_errors,
    )
