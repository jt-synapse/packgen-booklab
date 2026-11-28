"""Tests for the unified Typer + Rich CLI (`packgen.cli`)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import pymupdf
from pydantic import BaseModel
from typer.testing import CliRunner

from packgen.cli import app
from packgen.providers.base import ProviderError, UsageStats
from packgen.schemas import ChapterBlueprint, ConceptSpec, DrillPlanItem, DrillSpec

runner = CliRunner()

SAMPLE_PACK = Path("examples/sample-python-pack")
T = TypeVar("T", bound=BaseModel)


class _FakeCliProvider:
    """Deterministic offline LLMProvider for CLI generate tests."""

    def __init__(self, handler: Callable[[type[BaseModel], int], BaseModel]) -> None:
        self._handler = handler
        self.usage = UsageStats(input_tokens=120, output_tokens=45, calls=0)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        idx = self.usage.calls
        self.usage.calls += 1
        self.usage.input_tokens += 50
        self.usage.output_tokens += 25
        result = self._handler(response_model, idx)
        assert isinstance(result, response_model)
        return result


def _create_sample_chapter_pdf(pdf_path: Path, title: str = "1. Sequence Basics") -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 70), title, fontsize=18)
    page.insert_text((50, 110), "1.1 Indexing", fontsize=15)
    page.insert_text((50, 140), "Sequences support indexing and length checks.", fontsize=11)
    doc.save(pdf_path)
    doc.close()


def _make_valid_implement_drill(drill_id: str = "ch01-01-box-len") -> DrillSpec:
    return DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": drill_id,
                "title": "Implement Box",
                "concept_tag": "seq-protocol",
                "archetype": "implement",
                "difficulty": 1,
                "book_section": "Indexing",
                "optional_packages": [],
            },
            "prompt": {
                "statement": "Implement Box with __len__.",
                "hints": ["Return len(self._items)."],
            },
            "code": {
                "starter_code": (
                    "class Box:\n"
                    "    def __init__(self, items):\n"
                    "        self._items = list(items)\n"
                    "    def __len__(self):\n"
                    "        raise NotImplementedError\n"
                ),
                "solution_code": (
                    "class Box:\n"
                    "    def __init__(self, items):\n"
                    "        self._items = list(items)\n"
                    "    def __len__(self):\n"
                    "        return len(self._items)\n"
                ),
                "test_code": ">>> len(Box([1, 2]))\n2\n",
            },
            "inspect": {
                "script": (
                    "import inspect_kit\n"
                    "b = submission.Box([1, 2])\n"
                    'inspect_kit.emit("memory", inspect_kit.memory({"b": b}))\n'
                )
            },
        }
    )


def test_cli_help_commands() -> None:
    root = runner.invoke(app, ["--help"])
    assert root.exit_code == 0
    for cmd in ("scan", "extract", "generate", "validate"):
        assert cmd in root.stdout
        sub = runner.invoke(app, [cmd, "--help"])
        assert sub.exit_code == 0


def test_cli_validate_sample_pack_exits_zero() -> None:
    res = runner.invoke(app, ["validate", str(SAMPLE_PACK)])
    assert res.exit_code == 0
    assert "PASS" in res.stdout or "passed" in res.stdout.lower()


def test_cli_validate_broken_pack_exits_one(tmp_path: Path) -> None:
    pack = tmp_path / "broken-pack"
    shutil.copytree(SAMPLE_PACK, pack)
    drill_file = pack / "chapters/ch01-sample-basics/drills/02-refactor-squares.toml"
    drill_file.write_text(
        drill_file.read_text(encoding="utf-8").replace(
            "return [x * x for x in range(n)]",
            "return []",
        ),
        encoding="utf-8",
    )

    res = runner.invoke(app, ["validate", str(pack)])
    assert res.exit_code == 1
    assert "FAIL" in res.stdout or "fail" in res.stdout.lower()


def test_cli_validate_missing_optional_default_vs_strict(tmp_path: Path) -> None:
    pack = tmp_path / "opt-pack"
    shutil.copytree(SAMPLE_PACK, pack)
    drill_file = pack / "chapters/ch01-sample-basics/drills/01-implement-box.toml"
    drill_file.write_text(
        drill_file.read_text(encoding="utf-8").replace(
            "optional_packages = []",
            'optional_packages = ["nonexistent_pkg_999"]',
        ),
        encoding="utf-8",
    )

    relaxed = runner.invoke(app, ["validate", str(pack)])
    assert relaxed.exit_code == 0
    assert "skipped_optional=1" in relaxed.stdout
    assert "Warning:" in relaxed.stdout
    assert "ch01-01-implement-box" in relaxed.stdout
    assert "nonexistent_pkg_999" in relaxed.stdout

    strict = runner.invoke(app, ["validate", str(pack), "--strict-optional"])
    assert strict.exit_code == 1
    assert "nonexistent_pkg_999" in strict.stdout


def test_cli_scan_displays_chapters_and_skipped(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "book_pdfs"
    pdf_dir.mkdir()
    _create_sample_chapter_pdf(pdf_dir / "01. Data Model _ Fluent Test.pdf")
    _create_sample_chapter_pdf(pdf_dir / "preface.pdf", title="Preface")

    res = runner.invoke(app, ["scan", str(pdf_dir)])
    assert res.exit_code == 0
    assert "Fluent Test" in res.stdout
    assert "Data Model" in res.stdout
    assert "preface.pdf" in res.stdout


def test_cli_scan_missing_dir_exits_one(tmp_path: Path) -> None:
    res = runner.invoke(app, ["scan", str(tmp_path / "does-not-exist")])
    assert res.exit_code == 1


def test_cli_extract_writes_manifest_and_ir(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_sample_chapter_pdf(pdf_dir / "01. Data Model _ Demo Book.pdf")
    _create_sample_chapter_pdf(pdf_dir / "02. Sequences _ Demo Book.pdf", title="2. Sequences")

    res = runner.invoke(app, ["extract", str(pdf_dir), "--chapters", "1"])
    assert res.exit_code == 0

    work_dir = tmp_path / ".work" / "demo-book"
    manifest_path = work_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["id"] == "demo-book"
    assert (work_dir / "ir" / "ch01-data-model.json").is_file()
    assert (work_dir / "ir" / "ch01-data-model.md").is_file()
    assert not (work_dir / "ir" / "ch02-sequences.json").exists()


def test_cli_generate_runs_with_mock_provider(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_sample_chapter_pdf(pdf_dir / "01. Data Model _ Demo Book.pdf")

    def _handler(model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return ChapterBlueprint(
                chapter_id="ch01",
                concepts=[ConceptSpec(tag="seq-protocol", title="Sequence Protocol")],
                lesson_md=(
                    "# Data Model\n\n"
                    '```python runnable id="demo"\n'
                    "print('ok')\n"
                    "```\n"
                ),
                drill_plans=[
                    DrillPlanItem(
                        slug="box-len",
                        title="Implement Box",
                        concept_tag="seq-protocol",
                        archetype="implement",
                        difficulty=1,
                        section_ids=["S01"],
                        learning_objective="Implement __len__.",
                        inspector_kind="memory",
                    )
                ],
            )
        assert model is DrillSpec
        return _make_valid_implement_drill("ch01-01-box-len")

    fake_provider = _FakeCliProvider(_handler)
    captured: dict[str, Any] = {}

    def _fake_create_provider(
        provider: str,
        model: str | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
    ) -> _FakeCliProvider:
        captured["provider"] = provider
        captured["model"] = model
        captured["base_url"] = base_url
        captured["api_key_env"] = api_key_env
        return fake_provider

    monkeypatch.setattr("packgen.cli.create_provider", _fake_create_provider)

    res = runner.invoke(
        app,
        [
            "generate",
            str(pdf_dir),
            "--chapters",
            "1",
            "--profile",
            "fluent-python",
            "--provider",
            "openai",
            "--model",
            "gpt-test",
            "--max-retries",
            "1",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert captured == {
        "provider": "openai",
        "model": "gpt-test",
        "base_url": None,
        "api_key_env": None,
    }
    assert (tmp_path / "curriculum" / "demo-book" / "book.toml").is_file()
    assert (
        tmp_path
        / "curriculum"
        / "demo-book"
        / "chapters"
        / "ch01-data-model"
        / "drills"
        / "01-box-len.toml"
    ).is_file()
    assert (tmp_path / ".work" / "demo-book" / "manifest.json").is_file()
    assert "1" in res.stdout
    assert "220" in res.stdout or "calls" in res.stdout.lower()


def test_cli_generate_exits_one_on_provider_error(tmp_path: Path, monkeypatch: Any) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_sample_chapter_pdf(pdf_dir / "01. Data Model _ Demo Book.pdf")

    def _boom(**_kwargs: Any) -> Any:
        raise ProviderError("Missing API key env var GEMINI_API_KEY")

    monkeypatch.setattr("packgen.cli.create_provider", _boom)

    res = runner.invoke(app, ["generate", str(pdf_dir)])
    assert res.exit_code == 1
    assert "GEMINI_API_KEY" in res.stdout or "provider" in res.stdout.lower()


def test_cli_generate_blueprint_only_with_explicit_dirs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_sample_chapter_pdf(pdf_dir / "01. Data Model _ Demo Book.pdf")
    out_dir = tmp_path / "custom_out"
    work_dir = tmp_path / "custom_work"

    def _handler(model: type[BaseModel], _idx: int) -> BaseModel:
        assert model is ChapterBlueprint
        return ChapterBlueprint(
            chapter_id="ch01",
            concepts=[ConceptSpec(tag="seq-protocol", title="Sequence Protocol")],
            lesson_md="# Data Model\n\nIntro.\n",
            drill_plans=[
                DrillPlanItem(
                    slug="box-len",
                    title="Implement Box",
                    concept_tag="seq-protocol",
                    archetype="implement",
                    difficulty=1,
                    section_ids=["S01"],
                    learning_objective="Implement __len__.",
                )
            ],
        )

    fake_provider = _FakeCliProvider(_handler)
    monkeypatch.setattr("packgen.cli.create_provider", lambda **_kw: fake_provider)

    res = runner.invoke(
        app,
        [
            "generate",
            str(pdf_dir),
            "--blueprint-only",
            "--out",
            str(out_dir),
            "--work-dir",
            str(work_dir),
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert (work_dir / "blueprints" / "ch01-data-model.json").is_file()
    assert not (out_dir / "book.toml").exists()


def test_cli_rejects_non_positive_timeout_cleanly(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_sample_chapter_pdf(pdf_dir / "01. Data Model _ Demo Book.pdf")

    for bad_timeout in ("0", "-2"):
        val_res = runner.invoke(
            app, ["validate", str(SAMPLE_PACK), "--timeout", bad_timeout]
        )
        assert val_res.exit_code == 1
        assert "timeout" in val_res.stdout.lower()
        assert "ValidationError" not in val_res.stdout

        gen_res = runner.invoke(
            app, ["generate", str(pdf_dir), "--timeout", bad_timeout]
        )
        assert gen_res.exit_code == 1
        assert "timeout" in gen_res.stdout.lower()
        assert "ValidationError" not in gen_res.stdout

