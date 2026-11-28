"""Offline TDD tests for two-pass pedagogical prompts, generator, repair, and quarantine."""

import json
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import pymupdf
import pytest
from pydantic import BaseModel

from packgen.generator import ChapterBuildResult, GenerateConfig, generate_book_pack
from packgen.profiles.base import load_profile
from packgen.prompts import (
    RepairedSnippet,
    build_drill_repair_prompts,
    build_pass1_prompts,
    build_pass2_drill_prompts,
    build_snippet_repair_prompts,
)
from packgen.providers.base import (
    LLMProvider,
    ProviderError,
    StructuredOutputError,
    UsageStats,
)
from packgen.schemas import (
    BookMeta,
    ChapterBlueprint,
    ChapterMeta,
    ConceptSpec,
    DiscoveredChapter,
    DrillPlanItem,
    DrillSpec,
    HarnessResult,
    RunnableSnippet,
)
from packgen.validator import validate_pack

T = TypeVar("T", bound=BaseModel)


class FakeLLMProvider:
    """Deterministic in-memory LLMProvider recording prompts and returning scripted models."""

    def __init__(
        self,
        handler: Callable[[str, str, type[BaseModel], int], BaseModel],
    ) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.usage = UsageStats()

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        idx = len(self.calls)
        self.calls.append(
            {
                "index": idx,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_model": response_model,
            }
        )
        self.usage.calls += 1
        result = self._handler(system_prompt, user_prompt, response_model, idx)
        assert isinstance(result, response_model)
        return result


def _create_two_section_pdf(
    pdf_path: Path,
    chapter_heading: str,
    sec1_title: str,
    sec1_body: str,
    sec2_title: str,
    sec2_body: str,
) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 70), chapter_heading, fontsize=18)
    page.insert_text((50, 110), sec1_title, fontsize=15)
    page.insert_text((50, 140), sec1_body, fontsize=11)
    page.insert_text((50, 210), sec2_title, fontsize=15)
    page.insert_text((50, 240), sec2_body, fontsize=11)
    doc.save(pdf_path)
    doc.close()


def _make_valid_implement_drill(
    drill_id: str = "ch01-01-box-len",
    optional_packages: list[str] | None = None,
) -> DrillSpec:
    return DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": drill_id,
                "title": "Implement Box",
                "concept_tag": "seq-protocol",
                "archetype": "implement",
                "difficulty": 1,
                "book_section": "Sequences",
                "optional_packages": optional_packages or [],
            },
            "prompt": {
                "statement": "Implement Box with __len__ and __getitem__.",
                "hints": ["Delegate to self._items."],
            },
            "code": {
                "starter_code": (
                    "class Box:\n"
                    "    def __init__(self, items):\n"
                    "        self._items = list(items)\n"
                    "    def __len__(self):\n"
                    "        raise NotImplementedError\n"
                    "    def __getitem__(self, idx):\n"
                    "        raise NotImplementedError\n"
                ),
                "solution_code": (
                    "class Box:\n"
                    "    def __init__(self, items):\n"
                    "        self._items = list(items)\n"
                    "    def __len__(self):\n"
                    "        return len(self._items)\n"
                    "    def __getitem__(self, idx):\n"
                    "        return self._items[idx]\n"
                ),
                "test_code": ">>> b = Box([10, 20])\n>>> len(b)\n2\n>>> b[1]\n20\n",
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


def _make_valid_refactor_drill(drill_id: str = "ch01-02-squares-comp") -> DrillSpec:
    return DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": drill_id,
                "title": "Refactor to Comprehension",
                "concept_tag": "listcomps",
                "archetype": "refactor",
                "difficulty": 1,
                "book_section": "Comprehensions",
            },
            "prompt": {
                "statement": "Refactor squares(n) to use a list comprehension.",
                "hints": ["Use [x * x for x in range(n)]."],
            },
            "code": {
                "starter_code": (
                    "def squares(n):\n"
                    "    out = []\n"
                    "    for x in range(n):\n"
                    "        out.append(x * x)\n"
                    "    return out\n"
                ),
                "solution_code": "def squares(n):\n    return [x * x for x in range(n)]\n",
                "test_code": ">>> squares(4)\n[0, 1, 4, 9]\n",
            },
            "ast_rules": {
                "require_nodes": ["ListComp"],
                "forbid_nodes": ["For"],
                "forbid_calls": ["append"],
            },
        }
    )


def _make_valid_predict_drill(drill_id: str = "ch01-03-tuple-aug") -> DrillSpec:
    return DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": drill_id,
                "title": "Predict Tuple Augmented Assignment",
                "concept_tag": "seq-protocol",
                "archetype": "predict",
                "difficulty": 2,
                "book_section": "Tuples",
            },
            "prompt": {
                "statement": "Predict what happens when extending a list inside a tuple.",
                "hints": ["Augmented assignment runs __iadd__ then stores back into tuple."],
            },
            "predict": {
                "snippet": "t = (1, [20, 30])\nt[1] += [40]\n",
                "question": "What exception occurs?",
                "answer_mode": "choice",
                "choices": [
                    "No exception",
                    "Raises TypeError after mutating the inner list",
                ],
                "correct_choice": 1,
                "expected_exception": "TypeError",
                "explanation": "List __iadd__ mutates in place before tuple item assignment raises.",
            },
            "inspect": {
                "script": (
                    "import inspect_kit\n"
                    'inspect_kit.emit("bytecode", inspect_kit.bytecode("t[1] += [40]"))\n'
                )
            },
        }
    )


def test_prompts_contain_required_specs() -> None:
    profile = load_profile("fluent-python")
    chapter = DiscoveredChapter(
        number=1,
        title="The Python Data Model",
        slug="ch01-the-python-data-model",
        source_file="1. The Python Data Model _ Fluent Python.pdf",
        page_count=10,
    )
    concepts = [
        ConceptSpec(tag="seq-protocol", title="Sequence Protocol", prerequisites=[]),
    ]
    plan_item = DrillPlanItem(
        slug="box-len",
        title="Implement Box",
        concept_tag="seq-protocol",
        archetype="implement",
        difficulty=1,
        section_ids=["S01"],
        learning_objective="Implement __len__ and __getitem__",
        inspector_kind="memory",
    )

    p1_sys, p1_usr = build_pass1_prompts(
        ir_md="<!-- section: S01 | pages: 1-2 -->\n# Intro\nBody",
        chapter=chapter,
        profile=profile,
        python_version="3.14.7",
        prior_concepts=["prior-tag"],
    )
    assert "3.14.7" in p1_sys or "3.14.7" in p1_usr
    assert "runnable" in p1_sys
    assert "prior-tag" in p1_usr
    assert "S01" in p1_usr

    snip_sys, snip_usr = build_snippet_repair_prompts(
        RunnableSnippet(id="ch01-ex01", code="1 / 0", requires=[], expect_error=None),
        HarnessResult(
            mode="snippet",
            passed=False,
            python_version="3.14.7",
            duration_ms=10.0,
            error="ZeroDivisionError: division by zero",
        ),
    )
    assert "RepairedSnippet" in snip_sys or "code" in snip_sys
    assert "ch01-ex01" in snip_usr
    assert "ZeroDivisionError" in snip_usr

    p2_sys, p2_usr = build_pass2_drill_prompts(
        plan_item=plan_item,
        drill_id="ch01-01-box-len",
        focused_sections_md="<!-- section: S01 | pages: 1-2 -->\nContent",
        chapter_concepts=concepts,
        profile=profile,
        python_version="3.14.7",
    )
    for required_token in (
        "inspect_kit.bytecode",
        "inspect_kit.memory",
        "inspect_kit.unicode",
        "inspect_kit.emit",
        "3.14",
        "starter",
    ):
        assert required_token in p2_sys, f"Missing {required_token!r} in Pass 2 system prompt"
    assert "ch01-01-box-len" in p2_usr
    assert "seq-protocol" in p2_usr

    rep_sys, rep_usr = build_drill_repair_prompts(
        drill=_make_valid_implement_drill(),
        failure_reason="starter_code unexpectedly passed verification",
        harness_result=HarnessResult(
            mode="drill",
            passed=True,
            python_version="3.14.7",
            duration_ms=5.0,
        ),
    )
    assert "starter" in rep_sys.lower()
    assert "starter_code unexpectedly passed verification" in rep_usr


def test_generator_blueprint_only_and_resume_zero_llm_calls(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Sample Basics _ Sample Book.pdf",
        "1. Sample Basics",
        "Section One Intro",
        "UNIQUE_SEC1_MARKER explains basic objects.",
        "Section Two Sequences",
        "UNIQUE_SEC2_MARKER explains __len__ and listcomps.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "sample-book"
    work_dir = tmp_path / ".work" / "sample-book"

    blueprint = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[
            ConceptSpec(tag="seq-protocol", title="Sequence Protocol", prerequisites=[]),
            ConceptSpec(tag="listcomps", title="List Comprehensions", prerequisites=["seq-protocol"]),
        ],
        lesson_md=(
            "# Sample Basics\n\n"
            '```python runnable id="ch01-ex01"\n'
            "items = [1, 2, 3]\n"
            "print(len(items))\n"
            "```\n"
        ),
        drill_plans=[
            DrillPlanItem(
                slug="box-len",
                title="Implement Box",
                concept_tag="seq-protocol",
                archetype="implement",
                difficulty=1,
                section_ids=["S03"],
                learning_objective="Implement __len__ and __getitem__.",
                inspector_kind="memory",
            ),
            DrillPlanItem(
                slug="squares-comp",
                title="Refactor Squares",
                concept_tag="listcomps",
                archetype="refactor",
                difficulty=1,
                section_ids=["S03"],
                learning_objective="Use list comprehension.",
                ast_rule_intent="Require ListComp, forbid For.",
            ),
            DrillPlanItem(
                slug="tuple-aug",
                title="Predict Tuple Augmented Assignment",
                concept_tag="seq-protocol",
                archetype="predict",
                difficulty=2,
                section_ids=["S99"],  # non-existent -> fallback to full chapter IR
                learning_objective="Predict TypeError and inner mutation.",
                inspector_kind="bytecode",
            ),
        ],
    )

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return blueprint
        if model is DrillSpec:
            if "ch01-01-box-len" in user:
                assert "UNIQUE_SEC2_MARKER" in user
                assert "UNIQUE_SEC1_MARKER" not in user
                return _make_valid_implement_drill("ch01-01-box-len")
            if "ch01-02-squares-comp" in user:
                return _make_valid_refactor_drill("ch01-02-squares-comp")
            if "ch01-03-tuple-aug" in user:
                # Fallback to full IR when section_ids has no match
                assert "UNIQUE_SEC1_MARKER" in user
                assert "UNIQUE_SEC2_MARKER" in user
                return _make_valid_predict_drill("ch01-03-tuple-aug")
        raise AssertionError(f"Unexpected call for {model}: {user[:120]}")

    provider = FakeLLMProvider(handler)
    assert isinstance(provider, LLMProvider)

    # Run 1: blueprint_only=True
    cfg_bp = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        blueprint_only=True,
    )
    res1 = generate_book_pack(pdf_dir, provider, cfg_bp)
    assert len(res1) == 1
    assert isinstance(res1[0], ChapterBuildResult)
    assert res1[0].chapter_id == "ch01"
    assert res1[0].verified_drills == []
    assert res1[0].quarantined_drills == []
    assert res1[0].blueprint_path == work_dir / "blueprints" / "ch01-sample-basics.json"
    assert res1[0].blueprint_path.is_file()
    assert (work_dir / "ir" / "ch01-sample-basics.json").is_file()
    assert (work_dir / "manifest.json").is_file()
    assert not (out_dir / "book.toml").exists()
    assert provider.usage.calls == 1

    # Run 2: resume=True, blueprint_only=False -> reuses blueprint (0 Pass 1 calls), synthesizes 3 drills
    cfg_full = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        blueprint_only=False,
        resume=True,
    )
    res2 = generate_book_pack(pdf_dir, provider, cfg_full)
    assert len(res2) == 1
    assert res2[0].verified_drills == [
        "01-box-len.toml",
        "02-squares-comp.toml",
        "03-tuple-aug.toml",
    ]
    assert res2[0].quarantined_drills == []
    assert provider.usage.calls == 4  # 1 (previous) + 3 (Pass 2)

    report = validate_pack(out_dir, python_bin=sys.executable)
    assert report.passed is True
    assert len(report.chapters) == 1
    assert len(report.chapters[0].drills) == 3

    # Run 3: resume=True again -> 0 LLM calls
    calls_before = provider.usage.calls
    res3 = generate_book_pack(pdf_dir, provider, cfg_full)
    assert provider.usage.calls == calls_before
    assert res3[0].verified_drills == res2[0].verified_drills


def test_generator_repairs_failing_lesson_snippet(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Snippets _ Sample Book.pdf",
        "1. Snippets",
        "Basics",
        "Intro text.",
        "Examples",
        "More text.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "sample-book"
    work_dir = tmp_path / ".work" / "sample-book"

    broken_bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="seq-protocol", title="Basics", prerequisites=[])],
        lesson_md=(
            "# Snippets\n\n"
            '```python runnable id="ch01-ex01"\n'
            "print(1 / 0)\n"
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
                learning_objective="Implement Box.",
            )
        ],
    )

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return broken_bp
        if model is RepairedSnippet:
            assert "ch01-ex01" in user
            assert "ZeroDivisionError" in user
            return RepairedSnippet(code="print(10 // 2)")
        if model is DrillSpec:
            return _make_valid_implement_drill("ch01-01-box-len")
        raise AssertionError(f"Unexpected model {model}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    assert results[0].repaired_count == 1
    cached_bp = ChapterBlueprint.model_validate_json(
        results[0].blueprint_path.read_text(encoding="utf-8")
    )
    assert "print(10 // 2)" in cached_bp.lesson_md
    assert "1 / 0" not in cached_bp.lesson_md

    report = validate_pack(out_dir, python_bin=sys.executable)
    assert report.passed is True


def test_generator_targeted_drill_repair_broken_solution_and_presolved_starter(
    tmp_path: Path,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Repair Flow _ Sample Book.pdf",
        "1. Repair Flow",
        "Basics",
        "Box explanation.",
        "Details",
        "More explanation.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "sample-book"
    work_dir = tmp_path / ".work" / "sample-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="seq-protocol", title="Basics", prerequisites=[])],
        lesson_md='# Repair Flow\n\n```python runnable id="ch01-ex01"\nprint("ok")\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="box-len",
                title="Implement Box",
                concept_tag="seq-protocol",
                archetype="implement",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Implement Box.",
                inspector_kind="memory",
            )
        ],
    )

    drill_attempt = {"n": 0}
    repair_prompts: list[str] = []

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is DrillSpec:
            drill_attempt["n"] += 1
            if drill_attempt["n"] == 1:
                # Attempt 1: broken solution_code
                d = _make_valid_implement_drill("ch01-01-box-len")
                assert d.code is not None
                d.code.solution_code = (
                    "class Box:\n"
                    "    def __init__(self, items):\n"
                    "        self._items = list(items)\n"
                    "    def __len__(self):\n"
                    "        return 999\n"
                    "    def __getitem__(self, idx):\n"
                    "        return self._items[idx]\n"
                )
                return d
            if drill_attempt["n"] == 2:
                repair_prompts.append(user)
                # Attempt 2: pre-solved starter_code (Review Focus #4!)
                d = _make_valid_implement_drill("ch01-01-box-len")
                assert d.code is not None
                d.code.starter_code = d.code.solution_code
                return d
            if drill_attempt["n"] == 3:
                repair_prompts.append(user)
                # Attempt 3: valid drill
                return _make_valid_implement_drill("ch01-01-box-len")
        raise AssertionError(f"Unexpected call {model}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        max_retries=3,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    assert len(results) == 1
    assert results[0].repaired_count >= 1
    assert results[0].verified_drills == ["01-box-len.toml"]
    assert results[0].quarantined_drills == []

    # Verify exact harness failure diagnostics appeared in repair prompts
    assert len(repair_prompts) == 2
    assert "999" in repair_prompts[0] or "test_results" in repair_prompts[0]
    assert "starter" in repair_prompts[1].lower()

    report = validate_pack(out_dir, python_bin=sys.executable)
    assert report.passed is True


def test_generator_quarantines_unrepairable_and_missing_optional_drills(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Quarantine _ Sample Book.pdf",
        "1. Quarantine",
        "Basics",
        "Sequence concepts.",
        "Arrays",
        "Optional packages.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "sample-book"
    work_dir = tmp_path / ".work" / "sample-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="seq-protocol", title="Basics", prerequisites=[])],
        lesson_md='# Quarantine\n\n```python runnable id="ch01-ex01"\nprint("ok")\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="good-box",
                title="Good Box",
                concept_tag="seq-protocol",
                archetype="implement",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Valid drill.",
            ),
            DrillPlanItem(
                slug="always-broken",
                title="Always Broken",
                concept_tag="seq-protocol",
                archetype="implement",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Never passes.",
            ),
            DrillPlanItem(
                slug="needs-missing-pkg",
                title="Needs Missing Pkg",
                concept_tag="seq-protocol",
                archetype="implement",
                difficulty=2,
                section_ids=["S02"],
                learning_objective="Uses optional package.",
                optional_packages=["nonexistent_pkg_999"],
            ),
        ],
    )

    optional_calls = {"n": 0}
    broken_calls = {"n": 0}

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is DrillSpec:
            if "ch01-01-good-box" in user:
                return _make_valid_implement_drill("ch01-01-good-box")
            if "ch01-02-always-broken" in user:
                broken_calls["n"] += 1
                d = _make_valid_implement_drill("ch01-02-always-broken")
                assert d.code is not None
                d.code.solution_code = "class Box:\n    pass\n"
                return d
            if "ch01-03-needs-missing-pkg" in user:
                optional_calls["n"] += 1
                return _make_valid_implement_drill(
                    "ch01-03-needs-missing-pkg",
                    optional_packages=["nonexistent_pkg_999"],
                )
        raise AssertionError(f"Unexpected call {model}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        max_retries=2,
        allow_unverified_optional=False,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    assert len(results) == 1
    res = results[0]
    assert res.verified_drills == ["01-good-box.toml"]
    assert res.quarantined_drills == ["02-always-broken.toml", "03-needs-missing-pkg.toml"]

    # Unrepairable drill tried 1 + max_retries times; missing optional quarantined immediately (1 call)
    assert broken_calls["n"] == 3
    assert optional_calls["n"] == 1

    # Quarantined drills + diagnostics written to .work/<book>/failed/<chapter_dir>/
    failed_dir = work_dir / "failed" / res.chapter_dir_name
    assert (failed_dir / "02-always-broken.toml").is_file()
    assert (failed_dir / "02-always-broken.toml.diagnostics.json").is_file()
    assert (failed_dir / "03-needs-missing-pkg.toml").is_file()
    assert (failed_dir / "03-needs-missing-pkg.toml.diagnostics.json").is_file()

    opt_diag = json.loads(
        (failed_dir / "03-needs-missing-pkg.toml.diagnostics.json").read_text(encoding="utf-8")
    )
    assert "nonexistent_pkg_999" in opt_diag["missing_optional_packages"]

    # Quarantined drills excluded from curriculum/ and chapter.toml
    ch_dir = out_dir / "chapters" / res.chapter_dir_name
    assert not (ch_dir / "drills" / "02-always-broken.toml").exists()
    assert not (ch_dir / "drills" / "03-needs-missing-pkg.toml").exists()
    ch_meta = ChapterMeta.model_validate(
        tomllib.loads((ch_dir / "chapter.toml").read_text(encoding="utf-8"))
    )
    assert ch_meta.drills == ["01-good-box.toml"]

    book_meta = BookMeta.model_validate(
        tomllib.loads((out_dir / "book.toml").read_text(encoding="utf-8"))
    )
    assert "nonexistent_pkg_999" not in book_meta.optional_packages

    # Pack still validates cleanly!
    report = validate_pack(out_dir, python_bin=sys.executable)
    assert report.passed is True


def test_generator_allows_optional_package_when_flag_enabled(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Optional Allowed _ Sample Book.pdf",
        "1. Optional Allowed",
        "Arrays",
        "Optional dependency section.",
        "More",
        "Details.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "sample-book"
    work_dir = tmp_path / ".work" / "sample-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="arrays", title="Arrays", prerequisites=[])],
        lesson_md='# Optional\n\n```python runnable id="ch01-ex01"\nprint("ok")\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="opt-drill",
                title="Optional Drill",
                concept_tag="arrays",
                archetype="implement",
                difficulty=2,
                section_ids=["S01"],
                learning_objective="Uses optional pkg.",
                optional_packages=["nonexistent_pkg_999"],
            )
        ],
    )

    def handler(_sys: str, _user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        return _make_valid_implement_drill(
            "ch01-01-opt-drill", optional_packages=["nonexistent_pkg_999"]
        )

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        allow_unverified_optional=True,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    assert results[0].verified_drills == ["01-opt-drill.toml"]
    assert results[0].quarantined_drills == []

    book_meta = BookMeta.model_validate(
        tomllib.loads((out_dir / "book.toml").read_text(encoding="utf-8"))
    )
    assert "nonexistent_pkg_999" in book_meta.optional_packages

    relaxed_report = validate_pack(out_dir, python_bin=sys.executable, strict_optional=False)
    assert relaxed_report.passed is True
    assert relaxed_report.skipped_optional_count == 1


def test_generator_multichapter_subset_merges_book_toml_and_passes_prior_concepts(
    tmp_path: Path,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. First Chapter _ Multi Book.pdf",
        "1. First Chapter",
        "S1",
        "Ch1 prose.",
        "S2",
        "Ch1 more.",
    )
    _create_two_section_pdf(
        pdf_dir / "2. Second Chapter _ Multi Book.pdf",
        "2. Second Chapter",
        "S1",
        "Ch2 prose.",
        "S2",
        "Ch2 more.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "multi-book"
    work_dir = tmp_path / ".work" / "multi-book"

    bp1 = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="ch1-dunders", title="Dunders", prerequisites=[])],
        lesson_md='# Ch1\n\n```python runnable id="ch01-ex01"\nprint(1)\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="ch1-box",
                title="Box",
                concept_tag="ch1-dunders",
                archetype="implement",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Box.",
            )
        ],
    )
    bp2 = ChapterBlueprint(
        chapter_id="ch02",
        concepts=[
            ConceptSpec(tag="ch2-listcomps", title="Comps", prerequisites=["ch1-dunders"])
        ],
        lesson_md='# Ch2\n\n```python runnable id="ch02-ex01"\nprint(2)\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="ch2-squares",
                title="Squares",
                concept_tag="ch2-listcomps",
                archetype="refactor",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Listcomp.",
            )
        ],
    )

    ch2_pass1_users: list[str] = []

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            if "2. Second Chapter" in user:
                ch2_pass1_users.append(user)
                return bp2
            return bp1
        if model is DrillSpec:
            if "ch01-01-ch1-box" in user:
                return _make_valid_implement_drill("ch01-01-ch1-box")
            if "ch02-01-ch2-squares" in user:
                return _make_valid_refactor_drill("ch02-01-ch2-squares")
        raise AssertionError(f"Unexpected model {model}: {user[:100]}")

    provider = FakeLLMProvider(handler)

    # First generate chapter 1 only
    generate_book_pack(
        pdf_dir,
        provider,
        GenerateConfig(
            chapters={1},
            profile=profile,
            out_dir=out_dir,
            work_dir=work_dir,
            runtime_bin=sys.executable,
        ),
    )

    # Then generate chapter 2 only -> must preserve ch01 in book.toml and receive prior_concepts
    generate_book_pack(
        pdf_dir,
        provider,
        GenerateConfig(
            chapters={2},
            profile=profile,
            out_dir=out_dir,
            work_dir=work_dir,
            runtime_bin=sys.executable,
        ),
    )

    assert len(ch2_pass1_users) == 1
    assert "ch1-dunders" in ch2_pass1_users[0]

    book_meta = BookMeta.model_validate(
        tomllib.loads((out_dir / "book.toml").read_text(encoding="utf-8"))
    )
    assert book_meta.chapters == ["ch01-first-chapter", "ch02-second-chapter"]
    assert validate_pack(out_dir, python_bin=sys.executable).passed is True


def test_generator_repairs_empty_inspect_predict_and_corrupted_resume_drill(
    tmp_path: Path,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Predict Repair _ Sample Book.pdf",
        "1. Predict Repair",
        "S1",
        "Tuples and bytecode.",
        "S2",
        "More details.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "predict-book"
    work_dir = tmp_path / ".work" / "predict-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="tuple-aug", title="Tuple Mutability", prerequisites=[])],
        lesson_md='# Predict Repair\n\n```python runnable id="ch01-ex01"\nprint("hi")\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="tuple-aug",
                title="Predict Tuple",
                concept_tag="tuple-aug",
                archetype="predict",
                difficulty=2,
                section_ids=["S01"],
                learning_objective="Predict exception + inspect bytecode.",
                inspector_kind="bytecode",
            )
        ],
    )

    predict_attempts = {"n": 0}
    seen_repair_users: list[str] = []

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is DrillSpec:
            predict_attempts["n"] += 1
            if predict_attempts["n"] == 1:
                # Attempt 1: wrong expected_exception
                d = _make_valid_predict_drill("ch01-01-tuple-aug")
                assert d.predict is not None
                d.predict.expected_exception = "ValueError"
                return d
            if predict_attempts["n"] == 2:
                seen_repair_users.append(user)
                # Attempt 2: valid predict, but empty [inspect] panel!
                d = _make_valid_predict_drill("ch01-01-tuple-aug")
                assert d.inspect is not None
                d.inspect.script = "pass\n"
                return d
            # Attempt 3 (and any subsequent regeneration on resume): valid predict + inspect
            seen_repair_users.append(user)
            return _make_valid_predict_drill("ch01-01-tuple-aug")
        raise AssertionError(f"Unexpected call {model}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        max_retries=3,
    )
    res1 = generate_book_pack(pdf_dir, provider, cfg)
    assert res1[0].repaired_count == 1
    assert res1[0].verified_drills == ["01-tuple-aug.toml"]
    assert len(seen_repair_users) == 2
    assert "TypeError" in seen_repair_users[0]
    assert "inspect_panels" in seen_repair_users[1]
    assert validate_pack(out_dir, python_bin=sys.executable).passed is True

    # Corrupt the drill on disk and run with resume=True -> must detect & regenerate it
    drill_file = out_dir / "chapters" / res1[0].chapter_dir_name / "drills" / "01-tuple-aug.toml"
    drill_file.write_text(
        drill_file.read_text(encoding="utf-8").replace(
            'expected_exception = "TypeError"',
            'expected_exception = "KeyError"',
        ),
        encoding="utf-8",
    )
    calls_before = provider.usage.calls
    res2 = generate_book_pack(
        pdf_dir,
        provider,
        cfg.model_copy(update={"resume": True}),
    )
    assert provider.usage.calls == calls_before + 1
    assert res2[0].verified_drills == ["01-tuple-aug.toml"]
    assert validate_pack(out_dir, python_bin=sys.executable).passed is True


def test_generator_downgrades_unrepairable_and_missing_optional_lesson_snippets(
    tmp_path: Path,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Downgrade Snippets _ Sample Book.pdf",
        "1. Downgrade Snippets",
        "S1",
        "Intro.",
        "S2",
        "Details.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "downgrade-book"
    work_dir = tmp_path / ".work" / "downgrade-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="seq-protocol", title="Basics", prerequisites=[])],
        lesson_md=(
            "# Downgrade Snippets\n\n"
            '```python runnable id="ch01-ex01"\n'
            "print(1 / 0)\n"
            "```\n\n"
            '```python runnable id="ch01-ex02" requires="nonexistent_pkg_999"\n'
            "import nonexistent_pkg_999\n"
            "```\n\n"
            '```python runnable id="ch01-ex03"\n'
            "print('still runnable')\n"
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
                learning_objective="Implement Box.",
            )
        ],
    )

    snippet_repairs = {"n": 0}

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is RepairedSnippet:
            # Never repair missing-optional snippet; only attempt ch01-ex01 and still fail
            assert "ch01-ex01" in user
            snippet_repairs["n"] += 1
            return RepairedSnippet(code="print(undefined_name)")
        if model is DrillSpec:
            return _make_valid_implement_drill("ch01-01-box-len")
        raise AssertionError(f"Unexpected call {model}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        max_retries=1,
        allow_unverified_optional=False,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    assert snippet_repairs["n"] == 1
    assert results[0].repaired_count == 0

    lesson_text = (
        out_dir / "chapters" / results[0].chapter_dir_name / "lesson.md"
    ).read_text(encoding="utf-8")
    assert 'id="ch01-ex01"' not in lesson_text
    assert 'id="ch01-ex02"' not in lesson_text
    assert 'id="ch01-ex03"' in lesson_text
    assert "print(1 / 0)" in lesson_text
    assert "import nonexistent_pkg_999" in lesson_text

    report = validate_pack(out_dir, python_bin=sys.executable, strict_optional=True)
    assert report.passed is True


def test_generator_handles_malformed_runnable_fence_without_id(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Malformed Fence _ Sample Book.pdf",
        "1. Malformed Fence",
        "S1",
        "Intro.",
        "S2",
        "Details.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "malformed-book"
    work_dir = tmp_path / ".work" / "malformed-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="seq-protocol", title="Basics", prerequisites=[])],
        lesson_md=(
            "# Malformed Fence\n\n"
            "```python runnable\n"
            "print('missing id')\n"
            "```\n\n"
            '```python runnable id="   "\n'
            "print('blank id')\n"
            "```\n\n"
            '```python runnable id="ch01-ex01"\n'
            "print('valid id')\n"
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
                learning_objective="Implement Box.",
            )
        ],
    )

    def handler(_sys: str, _user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is DrillSpec:
            return _make_valid_implement_drill("ch01-01-box-len")
        raise AssertionError(f"Unexpected call {model}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    lesson_text = (
        out_dir / "chapters" / results[0].chapter_dir_name / "lesson.md"
    ).read_text(encoding="utf-8")
    assert "```python runnable\n" not in lesson_text
    assert 'id="   "' not in lesson_text
    assert "print('missing id')" in lesson_text
    assert '```python runnable id="ch01-ex01"' in lesson_text

    report = validate_pack(out_dir, python_bin=sys.executable)
    assert report.passed is True


def test_generator_rejects_and_repairs_or_quarantines_zero_test_refactor_drill(
    tmp_path: Path,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Zero Tests _ Sample Book.pdf",
        "1. Zero Tests",
        "S1",
        "List comprehensions.",
        "S2",
        "More details.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "zero-test-book"
    work_dir = tmp_path / ".work" / "zero-test-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="listcomps", title="Listcomps", prerequisites=[])],
        lesson_md='# Zero Tests\n\n```python runnable id="ch01-ex01"\nprint("ok")\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="repaired-comp",
                title="Repaired Comp",
                concept_tag="listcomps",
                archetype="refactor",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Use listcomp with real tests.",
                ast_rule_intent="Require ListComp, forbid For.",
            ),
            DrillPlanItem(
                slug="always-zero-tests",
                title="Always Zero Tests",
                concept_tag="listcomps",
                archetype="refactor",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Never gets real tests.",
                ast_rule_intent="Require ListComp, forbid For.",
            ),
        ],
    )

    repaired_attempts = {"n": 0}
    repair_users: list[str] = []

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is DrillSpec:
            if "ch01-01-repaired-comp" in user:
                repaired_attempts["n"] += 1
                if repaired_attempts["n"] == 1:
                    d = _make_valid_refactor_drill("ch01-01-repaired-comp")
                    assert d.code is not None
                    d.code.test_code = "# comment-only test_code\n"
                    return d
                repair_users.append(user)
                return _make_valid_refactor_drill("ch01-01-repaired-comp")
            if "ch01-02-always-zero-tests" in user:
                d = _make_valid_refactor_drill("ch01-02-always-zero-tests")
                assert d.code is not None
                d.code.test_code = "# still zero tests\n"
                return d
        raise AssertionError(f"Unexpected call {model}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        max_retries=1,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    assert results[0].repaired_count == 1
    assert results[0].verified_drills == ["01-repaired-comp.toml"]
    assert results[0].quarantined_drills == ["02-always-zero-tests.toml"]
    assert len(repair_users) == 1
    assert "0 tests" in repair_users[0] or "test_code" in repair_users[0]

    failed_dir = work_dir / "failed" / results[0].chapter_dir_name
    assert (failed_dir / "02-always-zero-tests.toml").is_file()
    assert (failed_dir / "02-always-zero-tests.toml.diagnostics.json").is_file()
    assert validate_pack(out_dir, python_bin=sys.executable).passed is True


def test_generator_normalizes_id_enforces_archetype_and_propagates_optional_packages(
    tmp_path: Path,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Normalization _ Sample Book.pdf",
        "1. Normalization",
        "S1",
        "Comprehensions and optional packages.",
        "S2",
        "More details.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "norm-book"
    work_dir = tmp_path / ".work" / "norm-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="listcomps", title="Listcomps", prerequisites=[])],
        lesson_md='# Norm\n\n```python runnable id="ch01-ex01"\nprint("ok")\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="squares-comp",
                title="Refactor Squares",
                concept_tag="listcomps",
                archetype="refactor",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Use list comprehension.",
                ast_rule_intent="Require ListComp, forbid For.",
            ),
            DrillPlanItem(
                slug="opt-merge",
                title="Optional Merge",
                concept_tag="listcomps",
                archetype="implement",
                difficulty=2,
                section_ids=["S01"],
                learning_objective="Use optional package.",
                optional_packages=["nonexistent_pkg_999"],
            ),
        ],
    )

    refactor_attempts = {"n": 0}
    repair_prompts: list[str] = []

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is DrillSpec:
            if "ch01-01-squares-comp" in user or "drifted-id" in user:
                refactor_attempts["n"] += 1
                if refactor_attempts["n"] == 1:
                    # Wrong archetype ("implement" instead of "refactor") + drifted id
                    return _make_valid_implement_drill("drifted-id-wrong")
                repair_prompts.append(user)
                # Repaired to "refactor", still has drifted id which must be normalized
                return _make_valid_refactor_drill("still-drifted-id")
            if "ch01-02-opt-merge" in user:
                # LLM forgot optional_packages in DrillMeta and drifted id
                return _make_valid_implement_drill("wrong-opt-id", optional_packages=[])
        raise AssertionError(f"Unexpected call {model}: {user[:120]}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        max_retries=2,
        allow_unverified_optional=True,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    assert results[0].repaired_count == 1
    assert results[0].verified_drills == ["01-squares-comp.toml", "02-opt-merge.toml"]
    assert len(repair_prompts) == 1
    assert "refactor" in repair_prompts[0].lower()

    ch_dir = out_dir / "chapters" / results[0].chapter_dir_name / "drills"
    d1 = DrillSpec.model_validate(tomllib.loads((ch_dir / "01-squares-comp.toml").read_text()))
    assert d1.meta.id == "ch01-01-squares-comp"
    assert d1.meta.archetype == "refactor"

    d2 = DrillSpec.model_validate(tomllib.loads((ch_dir / "02-opt-merge.toml").read_text()))
    assert d2.meta.id == "ch01-02-opt-merge"
    assert d2.meta.optional_packages == ["nonexistent_pkg_999"]

    book_meta = BookMeta.model_validate(
        tomllib.loads((out_dir / "book.toml").read_text(encoding="utf-8"))
    )
    assert "nonexistent_pkg_999" in book_meta.optional_packages


def test_generator_catches_structured_output_error_repairs_quarantines_and_strips_fences(
    tmp_path: Path,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Structured Errors _ Sample Book.pdf",
        "1. Structured Errors",
        "S1",
        "Error handling.",
        "S2",
        "Details.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "struct-err-book"
    work_dir = tmp_path / ".work" / "struct-err-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="basics", title="Basics", prerequisites=[])],
        lesson_md=(
            "# Structured Errors\n\n"
            '```python runnable id="ch01-ex01"\n'
            "print(1 / 0)\n"
            "```\n\n"
            '```python runnable id="ch01-ex02"\n'
            "print(undefined_var)\n"
            "```\n"
        ),
        drill_plans=[
            DrillPlanItem(
                slug="recovers-schema",
                title="Recovers Schema",
                concept_tag="basics",
                archetype="implement",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Recover from StructuredOutputError.",
            ),
            DrillPlanItem(
                slug="always-schema-error",
                title="Always Schema Error",
                concept_tag="basics",
                archetype="predict",
                difficulty=2,
                section_ids=["S02"],
                learning_objective="Never returns valid JSON.",
            ),
        ],
    )

    snip1_attempts = {"n": 0}
    drill1_attempts = {"n": 0}
    drill2_attempts = {"n": 0}
    drill1_repair_users: list[str] = []

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is RepairedSnippet:
            if "ch01-ex01" in user:
                snip1_attempts["n"] += 1
                if snip1_attempts["n"] == 1:
                    raise StructuredOutputError("Invalid JSON in RepairedSnippet")
                # Also wrapped in markdown fences -> must be stripped before verify/save
                return RepairedSnippet(code="```python\nprint(10 // 2)\n```")
            if "ch01-ex02" in user:
                raise StructuredOutputError("Always invalid RepairedSnippet")
        if model is DrillSpec:
            if "ch01-01-recovers-schema" in user:
                drill1_attempts["n"] += 1
                if drill1_attempts["n"] == 1:
                    raise StructuredOutputError("difficulty must be 1, 2, or 3; got 9")
                drill1_repair_users.append(user)
                return _make_valid_implement_drill("ch01-01-recovers-schema")
            if "ch01-02-always-schema-error" in user:
                drill2_attempts["n"] += 1
                raise StructuredOutputError("Model refused structured output")
        raise AssertionError(f"Unexpected call {model}: {user[:120]}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
        max_retries=2,
    )
    results = generate_book_pack(pdf_dir, provider, cfg)
    assert len(results) == 1
    res = results[0]
    assert res.verified_drills == ["01-recovers-schema.toml"]
    assert res.quarantined_drills == ["02-always-schema-error.toml"]
    # 1 snippet repair + 1 drill repair = 2
    assert res.repaired_count == 2
    assert len(drill1_repair_users) == 1
    assert "difficulty must be 1, 2, or 3" in drill1_repair_users[0]
    assert drill2_attempts["n"] == 3  # 1 initial + 2 retries

    lesson_text = (out_dir / "chapters" / res.chapter_dir_name / "lesson.md").read_text(
        encoding="utf-8"
    )
    assert 'id="ch01-ex01"' in lesson_text
    assert "```python\nprint(10 // 2)" not in lesson_text
    assert "print(10 // 2)" in lesson_text
    # ex02 exhausted StructuredOutputError retries and was downgraded cleanly
    assert 'id="ch01-ex02"' not in lesson_text
    assert "print(undefined_var)" in lesson_text

    failed_dir = work_dir / "failed" / res.chapter_dir_name
    diag_path = failed_dir / "02-always-schema-error.toml.diagnostics.json"
    assert diag_path.is_file()
    assert not (failed_dir / "02-always-schema-error.toml").exists()
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["drill_id"] == "ch01-02-always-schema-error"
    assert "refused" in diag["failure_reason"].lower()
    assert len(diag["attempts"]) == 3

    assert validate_pack(out_dir, python_bin=sys.executable).passed is True


def test_generator_persists_verified_drills_incrementally_for_resume(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _create_two_section_pdf(
        pdf_dir / "1. Incremental _ Sample Book.pdf",
        "1. Incremental",
        "S1",
        "First.",
        "S2",
        "Second.",
    )

    profile = load_profile("generic-python")
    out_dir = tmp_path / "curriculum" / "inc-book"
    work_dir = tmp_path / ".work" / "inc-book"

    bp = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="basics", title="Basics", prerequisites=[])],
        lesson_md='# Inc\n\n```python runnable id="ch01-ex01"\nprint("ok")\n```\n',
        drill_plans=[
            DrillPlanItem(
                slug="first-box",
                title="First Box",
                concept_tag="basics",
                archetype="implement",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="First drill.",
            ),
            DrillPlanItem(
                slug="second-refactor",
                title="Second Refactor",
                concept_tag="basics",
                archetype="refactor",
                difficulty=1,
                section_ids=["S02"],
                learning_objective="Second drill.",
            ),
        ],
    )

    should_fail_second = {"flag": True}
    drill1_calls = {"n": 0}

    def handler(_sys: str, user: str, model: type[BaseModel], _idx: int) -> BaseModel:
        if model is ChapterBlueprint:
            return bp
        if model is DrillSpec:
            if "ch01-01-first-box" in user:
                drill1_calls["n"] += 1
                return _make_valid_implement_drill("ch01-01-first-box")
            if "ch01-02-second-refactor" in user:
                if should_fail_second["flag"]:
                    raise ProviderError("Simulated network failure mid-chapter")
                return _make_valid_refactor_drill("ch01-02-second-refactor")
        raise AssertionError(f"Unexpected call {model}")

    provider = FakeLLMProvider(handler)
    cfg = GenerateConfig(
        profile=profile,
        out_dir=out_dir,
        work_dir=work_dir,
        runtime_bin=sys.executable,
    )

    with pytest.raises(ProviderError, match="Simulated network failure"):
        generate_book_pack(pdf_dir, provider, cfg)

    first_drill_path = out_dir / "chapters" / "ch01-incremental" / "drills" / "01-first-box.toml"
    assert first_drill_path.is_file()
    assert drill1_calls["n"] == 1

    should_fail_second["flag"] = False
    res = generate_book_pack(pdf_dir, provider, cfg.model_copy(update={"resume": True}))
    assert drill1_calls["n"] == 1  # Reused incrementally persisted drill with 0 extra LLM calls
    assert res[0].verified_drills == ["01-first-box.toml", "02-second-refactor.toml"]
    assert validate_pack(out_dir, python_bin=sys.executable).passed is True


