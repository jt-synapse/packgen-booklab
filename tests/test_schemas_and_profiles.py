"""Tests for locked v1 pack schemas, harness result schema, and book profiles."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from packgen.profiles.base import BookProfile, Verifier, load_profile
from packgen.schemas import (
    AstRules,
    BookManifest,
    BookMeta,
    ChapterBlueprint,
    ChapterIR,
    ChapterMeta,
    ConceptSpec,
    DiscoveredChapter,
    DrillPlanItem,
    DrillSpec,
    HarnessResult,
    IRBlock,
    IRSection,
    KeywordArgRule,
    RunnableSnippet,
)


def test_sample_pack_validates_against_schemas() -> None:
    root = Path("examples/sample-python-pack")
    book = BookMeta.model_validate(tomllib.loads((root / "book.toml").read_text(encoding="utf-8")))
    assert book.schema_version == 1
    assert book.id == "sample-python-pack"

    ch_dir = root / "chapters" / book.chapters[0]
    ch = ChapterMeta.model_validate(
        tomllib.loads((ch_dir / "chapter.toml").read_text(encoding="utf-8"))
    )
    assert ch.schema_version == 1
    assert len(ch.drills) == 3

    for fname in ch.drills:
        drill = DrillSpec.model_validate(
            tomllib.loads((ch_dir / "drills" / fname).read_text(encoding="utf-8"))
        )
        assert drill.schema_version == 1


def test_drill_spec_enforces_archetype_table_invariants() -> None:
    base = {
        "schema_version": 1,
        "meta": {
            "id": "d1",
            "title": "T",
            "concept_tag": "c",
            "archetype": "predict",
            "difficulty": 1,
            "book_section": "S",
        },
        "prompt": {"statement": "Q", "hints": ["h1"]},
    }
    # predict missing [predict]
    with pytest.raises(ValidationError):
        DrillSpec.model_validate(base)

    # predict cannot include [code]
    with pytest.raises(ValidationError):
        DrillSpec.model_validate(
            {
                **base,
                "code": {
                    "starter_code": "x=1",
                    "solution_code": "x=1",
                    "test_code": ">>> x\n1",
                },
                "predict": {
                    "snippet": "x=1",
                    "question": "q",
                    "answer_mode": "exact_output",
                    "expected_output": "",
                    "explanation": "e",
                },
            }
        )

    # predict cannot include [ast_rules]
    with pytest.raises(ValidationError):
        DrillSpec.model_validate(
            {
                **base,
                "ast_rules": {"require_nodes": ["ListComp"]},
                "predict": {
                    "snippet": "print(1)",
                    "question": "q",
                    "answer_mode": "exact_output",
                    "expected_output": "1",
                    "explanation": "e",
                },
            }
        )

    # implement / refactor require [code] and forbid [predict]
    for archetype in ("implement", "refactor"):
        with pytest.raises(ValidationError):
            DrillSpec.model_validate(
                {
                    **base,
                    "meta": {**base["meta"], "archetype": archetype},
                }
            )
        with pytest.raises(ValidationError):
            DrillSpec.model_validate(
                {
                    **base,
                    "meta": {**base["meta"], "archetype": archetype},
                    "code": {
                        "starter_code": "x=0",
                        "solution_code": "x=1",
                        "test_code": ">>> x\n1",
                    },
                    "predict": {
                        "snippet": "print(1)",
                        "question": "q",
                        "answer_mode": "exact_output",
                        "expected_output": "1",
                        "explanation": "e",
                    },
                }
            )


def test_predict_answer_mode_validation() -> None:
    def _make_predict(predict_dict: dict) -> DrillSpec:
        return DrillSpec.model_validate(
            {
                "schema_version": 1,
                "meta": {
                    "id": "d-pred",
                    "title": "Predict",
                    "concept_tag": "c",
                    "archetype": "predict",
                    "difficulty": 2,
                    "book_section": "S",
                },
                "prompt": {"statement": "Trace the code."},
                "predict": predict_dict,
                "inspect": {"script": "import inspect_kit\ninspect_kit.emit('memory', [])"},
            }
        )

    # choice mode requires non-empty choices and valid 0-based correct_choice
    with pytest.raises(ValidationError):
        _make_predict(
            {
                "snippet": "print(1)",
                "question": "What?",
                "answer_mode": "choice",
                "choices": [],
                "correct_choice": 0,
                "explanation": "e",
            }
        )
    with pytest.raises(ValidationError):
        _make_predict(
            {
                "snippet": "print(1)",
                "question": "What?",
                "answer_mode": "choice",
                "choices": ["A", "B"],
                "correct_choice": 2,
                "explanation": "e",
            }
        )
    with pytest.raises(ValidationError):
        _make_predict(
            {
                "snippet": "print(1)",
                "question": "What?",
                "answer_mode": "choice",
                "choices": ["A", "B"],
                "explanation": "e",
            }
        )

    # exact_output requires expected_output (not None)
    with pytest.raises(ValidationError):
        _make_predict(
            {
                "snippet": "print(1)",
                "question": "What?",
                "answer_mode": "exact_output",
                "explanation": "e",
            }
        )
    ok_exact = _make_predict(
        {
            "snippet": "print(1)",
            "question": "What?",
            "answer_mode": "exact_output",
            "expected_output": "1",
            "explanation": "Prints 1.",
        }
    )
    assert ok_exact.predict is not None
    assert ok_exact.inspect is not None

    # exception mode requires non-empty expected_exception
    with pytest.raises(ValidationError):
        _make_predict(
            {
                "snippet": "1/0",
                "question": "What?",
                "answer_mode": "exception",
                "expected_exception": "",
                "explanation": "e",
            }
        )
    ok_exc = _make_predict(
        {
            "snippet": "1/0",
            "question": "What?",
            "answer_mode": "exception",
            "expected_exception": "ZeroDivisionError",
            "explanation": "Dividing by zero raises ZeroDivisionError.",
        }
    )
    assert ok_exc.predict is not None


def test_schema_version_must_be_1() -> None:
    with pytest.raises(ValidationError):
        BookMeta.model_validate(
            {
                "schema_version": 2,
                "id": "b",
                "title": "B",
                "profile": "generic-python",
            }
        )


def test_pipeline_models_roundtrip_and_pinned_fields() -> None:
    ch = DiscoveredChapter(
        number=1,
        title="The Python Data Model",
        slug="the-python-data-model",
        source_file="1. The Python Data Model _ Fluent Python, 2nd Edition.pdf",
        page_count=20,
    )
    manifest = BookManifest(
        id="fluent-python-2e",
        title="Fluent Python, 2nd Edition",
        source_dir=".",
        chapters=[ch],
        skipped_files=["Index _ Fluent Python, 2nd Edition.pdf"],
    )
    assert manifest.chapters[0].page_count == 20

    block = IRBlock(kind="doctest", text=">>> 1 + 1\n2", page=3, level=None)
    section = IRSection(
        id="S01",
        heading="A Pythonic Card Deck",
        level=2,
        page_start=2,
        page_end=5,
        blocks=[block],
    )
    ir = ChapterIR(chapter=ch, sections=[section])
    assert ir.sections[0].blocks[0].kind == "doctest"

    snippet = RunnableSnippet(id="ch01-ex01", code="print(1)", requires=[], expect_error=None)
    assert snippet.id == "ch01-ex01"

    blueprint = ChapterBlueprint(
        chapter_id="ch01",
        concepts=[ConceptSpec(tag="dunders", title="Special Methods", prerequisites=[])],
        lesson_md="# Ch 1\n",
        drill_plans=[
            DrillPlanItem(
                slug="deck",
                title="Implement Deck",
                concept_tag="dunders",
                archetype="implement",
                difficulty=1,
                section_ids=["S01"],
                learning_objective="Implement __len__ and __getitem__",
                ast_rule_intent="Forbid explicit loop",
                inspector_kind="memory",
                optional_packages=[],
            )
        ],
    )
    assert blueprint.drill_plans[0].inspector_kind == "memory"

    ast_rules = AstRules(
        require_nodes=["ListComp"],
        require_keyword_args=[KeywordArgRule(call="open", kwarg="encoding")],
    )
    assert ast_rules.require_keyword_args[0].kwarg == "encoding"


def test_harness_result_matches_runner_payload() -> None:
    drill = Path(
        "examples/sample-python-pack/chapters/ch01-sample-basics/drills/03-predict-aliasing.toml"
    )
    proc = subprocess.run(
        [sys.executable, "harness/runner.py", "--mode", "predict", "--drill", str(drill)],
        capture_output=True,
        text=True,
        check=False,
    )
    raw = json.loads(proc.stdout)
    result = HarnessResult.model_validate(raw)
    assert result.schema_version == 1
    assert result.mode == "predict"
    assert result.passed is True
    assert result.predict_result is not None
    assert result.predict_result.actual_exception == "TypeError"
    assert set(HarnessResult.model_fields.keys()) == set(raw.keys())


def test_load_builtin_profiles_and_custom_path(tmp_path: Path) -> None:
    fp = load_profile("fluent-python")
    gp = load_profile("generic-python")
    assert isinstance(fp, BookProfile)
    assert fp.language == "python" and fp.verifier == "python"
    assert "3.14" in fp.system_rubric or "dis.get_instructions" in fp.system_rubric
    assert "paraphras" in fp.system_rubric.lower()
    assert fp.archetype_mix == {"implement": 3, "refactor": 2, "predict": 2}
    assert gp.id == "generic-python"
    assert gp.target_drills_min == 6 and gp.target_drills_max == 9

    custom = tmp_path / "custom.toml"
    custom.write_text(
        'id = "custom"\n'
        'language = "python"\n'
        'verifier = "python"\n'
        'system_rubric = "Be concise."\n'
        '[archetype_mix]\n'
        'implement = 4\n'
        'refactor = 2\n'
        'predict = 1\n',
        encoding="utf-8",
    )
    loaded = load_profile(str(custom))
    assert loaded.id == "custom"
    assert loaded.archetype_mix["implement"] == 4

    with pytest.raises(FileNotFoundError):
        load_profile("does-not-exist-profile")

    assert hasattr(Verifier, "verify_drill")
    assert hasattr(Verifier, "verify_snippet")

    # Structured output JSON schemas generate cleanly for LLM providers
    assert "properties" in DrillSpec.model_json_schema()
    assert "properties" in ChapterBlueprint.model_json_schema()


def test_difficulty_validator_accepts_1_to_3_and_rejects_invalid_or_bool() -> None:
    base_plan = {
        "slug": "box",
        "title": "Box",
        "concept_tag": "seq",
        "archetype": "implement",
        "section_ids": ["S01"],
        "learning_objective": "Obj",
    }
    base_meta = {
        "schema_version": 1,
        "meta": {
            "id": "ch01-01-box",
            "title": "Box",
            "concept_tag": "seq",
            "archetype": "implement",
            "book_section": "Sec",
        },
        "prompt": {"statement": "Do it."},
        "code": {
            "starter_code": "pass",
            "solution_code": "x = 1",
            "test_code": ">>> x\n1\n",
        },
    }

    for valid in (1, 2, 3):
        assert DrillPlanItem.model_validate({**base_plan, "difficulty": valid}).difficulty == valid
        drill = DrillSpec.model_validate(
            {**base_meta, "meta": {**base_meta["meta"], "difficulty": valid}}
        )
        assert drill.meta.difficulty == valid

    for invalid in (0, 4, -1, True, False, "1", 1.5):
        with pytest.raises(ValidationError):
            DrillPlanItem.model_validate({**base_plan, "difficulty": invalid})
        with pytest.raises(ValidationError):
            DrillSpec.model_validate(
                {**base_meta, "meta": {**base_meta["meta"], "difficulty": invalid}}
            )

    bp_schema = ChapterBlueprint.model_json_schema()
    plan_diff_schema = bp_schema["$defs"]["DrillPlanItem"]["properties"]["difficulty"]
    assert plan_diff_schema == {"title": "Difficulty", "type": "integer"}

    drill_schema = DrillSpec.model_json_schema()
    meta_diff_schema = drill_schema["$defs"]["DrillMeta"]["properties"]["difficulty"]
    assert meta_diff_schema == {"title": "Difficulty", "type": "integer"}
