"""Tests for PythonVerifier and offline pack validator."""

import shutil
import tomllib
from pathlib import Path

from packgen.profiles.base import Verifier
from packgen.schemas import DrillSpec
from packgen.validator import (
    ChapterValidationReport,
    DrillValidationItem,
    PackValidationReport,
    PythonVerifier,
    SnippetValidationItem,
    validate_pack,
)

SAMPLE_PACK = Path("examples/sample-python-pack")


def test_python_verifier_conforms_to_protocol() -> None:
    verifier = PythonVerifier()
    assert isinstance(verifier, Verifier)

    drill_path = SAMPLE_PACK / "chapters/ch01-sample-basics/drills/01-implement-box.toml"
    drill = DrillSpec.model_validate(tomllib.loads(drill_path.read_text(encoding="utf-8")))

    sol_res = verifier.verify_drill(drill, "solution", runtime_bin="python3", timeout_s=5.0)
    assert sol_res.passed is True
    assert sol_res.inspect_panels is not None
    assert sol_res.inspect_panels["memory"] is not None

    starter_res = verifier.verify_drill(drill, "starter", runtime_bin="python3", timeout_s=5.0)
    assert starter_res.passed is False

    pred_path = SAMPLE_PACK / "chapters/ch01-sample-basics/drills/03-predict-aliasing.toml"
    pred_drill = DrillSpec.model_validate(tomllib.loads(pred_path.read_text(encoding="utf-8")))
    pred_res = verifier.verify_drill(pred_drill, "predict", runtime_bin="python3", timeout_s=5.0)
    assert pred_res.passed is True
    assert pred_res.inspect_panels is not None
    assert pred_res.inspect_panels["bytecode"] is not None

    snip_ok = verifier.verify_snippet(
        "print(1 + 2)\n", requires=[], expect_error=None, runtime_bin="python3", timeout_s=5.0
    )
    assert snip_ok.passed is True

    snip_err = verifier.verify_snippet(
        "1 / 0\n",
        requires=[],
        expect_error="ZeroDivisionError",
        runtime_bin="python3",
        timeout_s=5.0,
    )
    assert snip_err.passed is True


def test_validate_sample_python_pack_passes() -> None:
    report = validate_pack(SAMPLE_PACK)
    assert isinstance(report, PackValidationReport)
    assert report.passed is True
    assert report.skipped_optional_count == 0
    assert report.errors == []
    assert len(report.chapters) == 1

    ch = report.chapters[0]
    assert isinstance(ch, ChapterValidationReport)
    assert ch.passed is True
    assert len(ch.snippets) == 2
    assert all(isinstance(s, SnippetValidationItem) and s.status == "passed" for s in ch.snippets)
    assert len(ch.drills) == 3
    assert all(isinstance(d, DrillValidationItem) and d.status == "passed" for d in ch.drills)


def test_validate_catches_presolved_starter(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(SAMPLE_PACK, pack)
    drill_file = pack / "chapters/ch01-sample-basics/drills/02-refactor-squares.toml"
    text = drill_file.read_text(encoding="utf-8")
    # Replace starter loop with already-solved comprehension
    drill_file.write_text(
        text.replace(
            "res = []\n    for x in range(n):\n        res.append(x * x)\n    return res",
            "return [x * x for x in range(n)]",
        ),
        encoding="utf-8",
    )
    report = validate_pack(pack)
    assert report.passed is False
    assert any("starter" in e.lower() for e in report.errors)
    refactor_item = next(
        d for d in report.chapters[0].drills if d.filename == "02-refactor-squares.toml"
    )
    assert refactor_item.status == "failed"
    assert refactor_item.starter_failed is False


def test_validate_missing_optional_package_default_vs_strict(tmp_path: Path) -> None:  # Review Focus #5
    pack = tmp_path / "pack"
    shutil.copytree(SAMPLE_PACK, pack)
    drill_file = pack / "chapters/ch01-sample-basics/drills/01-implement-box.toml"
    drill_file.write_text(
        drill_file.read_text(encoding="utf-8").replace(
            "optional_packages = []",
            'optional_packages = ["nonexistent_pkg_999"]',
        ),
        encoding="utf-8",
    )
    relaxed = validate_pack(pack, strict_optional=False)
    strict = validate_pack(pack, strict_optional=True)

    assert relaxed.passed is True
    assert relaxed.skipped_optional_count == 1
    skipped_drill = next(
        d for d in relaxed.chapters[0].drills if d.filename == "01-implement-box.toml"
    )
    assert skipped_drill.status == "skipped_optional"
    assert skipped_drill.missing_optional_packages == ["nonexistent_pkg_999"]
    # Starter check must not run when solution was skipped due to missing optional packages
    assert skipped_drill.starter_result is None
    assert skipped_drill.starter_failed is None

    assert strict.passed is False
    assert strict.skipped_optional_count == 1
    assert any("nonexistent_pkg_999" in e for e in strict.errors)


def test_validate_catches_broken_solution_and_ast_violation(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(SAMPLE_PACK, pack)
    drill_file = pack / "chapters/ch01-sample-basics/drills/02-refactor-squares.toml"
    text = drill_file.read_text(encoding="utf-8")
    # Make solution violate forbid_nodes=["For"] and return wrong result
    drill_file.write_text(
        text.replace(
            "return [x * x for x in range(n)]",
            "out = []\n    for x in range(n):\n        out.append(x)\n    return out",
        ),
        encoding="utf-8",
    )
    report = validate_pack(pack)
    assert report.passed is False
    item = next(d for d in report.chapters[0].drills if d.filename == "02-refactor-squares.toml")
    assert item.status == "failed"
    assert item.solution_passed is False


def test_validate_catches_broken_predict_and_empty_inspect(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(SAMPLE_PACK, pack)

    # Break predict expected_exception
    pred_file = pack / "chapters/ch01-sample-basics/drills/03-predict-aliasing.toml"
    pred_file.write_text(
        pred_file.read_text(encoding="utf-8").replace(
            'expected_exception = "TypeError"',
            'expected_exception = "ValueError"',
        ),
        encoding="utf-8",
    )
    # Also make [inspect] script emit nothing on 01-implement-box.toml
    box_file = pack / "chapters/ch01-sample-basics/drills/01-implement-box.toml"
    box_file.write_text(
        box_file.read_text(encoding="utf-8").replace(
            'inspect_kit.emit("memory", inspect_kit.memory({"b1": b1, "b2": b2}))',
            "pass",
        ),
        encoding="utf-8",
    )

    report = validate_pack(pack)
    assert report.passed is False
    box_item = next(d for d in report.chapters[0].drills if d.filename == "01-implement-box.toml")
    pred_item = next(d for d in report.chapters[0].drills if d.filename == "03-predict-aliasing.toml")
    assert box_item.status == "failed"
    assert box_item.inspect_ok is False
    assert pred_item.status == "failed"
    assert pred_item.solution_passed is False


def test_validate_catches_empty_inspect_on_predict(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(SAMPLE_PACK, pack)
    pred_file = pack / "chapters/ch01-sample-basics/drills/03-predict-aliasing.toml"
    pred_file.write_text(
        pred_file.read_text(encoding="utf-8").replace(
            'inspect_kit.emit("bytecode", inspect_kit.bytecode("t[2] += [50, 60]"))',
            "pass",
        ),
        encoding="utf-8",
    )
    report = validate_pack(pack)
    assert report.passed is False
    pred_item = next(d for d in report.chapters[0].drills if d.filename == "03-predict-aliasing.toml")
    assert pred_item.status == "failed"
    assert pred_item.inspect_ok is False


def test_validate_lesson_snippet_failure_and_optional_skip(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(SAMPLE_PACK, pack)
    lesson_file = pack / "chapters/ch01-sample-basics/lesson.md"
    lesson_file.write_text(
        lesson_file.read_text(encoding="utf-8")
        + '\n```python runnable id="sample-opt" requires="missing_opt_pkg_xyz"\nimport missing_opt_pkg_xyz\n```\n'
        + '\n```python runnable id="sample-bad"\n1 / 0\n```\n',
        encoding="utf-8",
    )
    report = validate_pack(pack, strict_optional=False)
    assert report.passed is False
    assert report.skipped_optional_count == 1
    statuses = {s.id: s.status for s in report.chapters[0].snippets}
    assert statuses["sample-01"] == "passed"
    assert statuses["sample-02"] == "passed"
    assert statuses["sample-opt"] == "skipped_optional"
    assert statuses["sample-bad"] == "failed"


def test_validate_chapter_filter_and_missing_files(tmp_path: Path) -> None:
    report_ch1 = validate_pack(SAMPLE_PACK, chapters={1})
    assert report_ch1.passed is True
    assert len(report_ch1.chapters) == 1

    report_missing_ch = validate_pack(SAMPLE_PACK, chapters={99})
    assert report_missing_ch.passed is False
    assert len(report_missing_ch.chapters) == 0

    missing_book_report = validate_pack(tmp_path / "does-not-exist")
    assert missing_book_report.passed is False
    assert len(missing_book_report.errors) >= 1


def test_validate_rejects_zero_test_implement_and_refactor_drills(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(SAMPLE_PACK, pack)

    impl_file = pack / "chapters/ch01-sample-basics/drills/01-implement-box.toml"
    impl_text = impl_file.read_text(encoding="utf-8")
    impl_file.write_text(
        impl_text.split('test_code = """')[0]
        + 'test_code = """\n# comment-only test_code\n"""\n\n[inspect]\n'
        + impl_text.split("[inspect]\n", 1)[1],
        encoding="utf-8",
    )

    ref_file = pack / "chapters/ch01-sample-basics/drills/02-refactor-squares.toml"
    ref_text = ref_file.read_text(encoding="utf-8")
    ref_file.write_text(
        ref_text.split('test_code = """')[0]
        + 'test_code = """\n# zero tests here\n"""\n\n[ast_rules]\n'
        + ref_text.split("[ast_rules]\n", 1)[1],
        encoding="utf-8",
    )

    report = validate_pack(pack)
    assert report.passed is False

    impl_item = next(
        d for d in report.chapters[0].drills if d.filename == "01-implement-box.toml"
    )
    ref_item = next(
        d for d in report.chapters[0].drills if d.filename == "02-refactor-squares.toml"
    )
    assert impl_item.status == "failed"
    assert impl_item.solution_passed is False
    assert any("0 tests" in e for e in impl_item.errors)

    assert ref_item.status == "failed"
    assert ref_item.solution_passed is False
    assert any("0 tests" in e for e in ref_item.errors)
