"""Tests for canonical TOML serializer and lesson.md runnable fence parser."""

import tomllib
from pathlib import Path

import pytest

from packgen.schemas import BookMeta, ChapterMeta, ConceptSpec, DrillSpec
from packgen.serializer import (
    downgrade_malformed_runnable_fences,
    downgrade_runnable_snippet,
    parse_runnable_snippets,
    replace_runnable_snippet,
    write_book_toml,
    write_chapter_pack,
    write_drill_toml,
)


def test_parse_and_replace_runnable_snippets() -> None:
    md = (
        "Intro\n"
        '```python runnable id="s1" requires="numpy,pyuca"\nimport numpy\n```\n'
        '```python\n# non-runnable\n```\n'
        '```python runnable id="s2" expect_error="TypeError"\n1 + "a"\n```\n'
    )
    snips = parse_runnable_snippets(md)
    assert [s.id for s in snips] == ["s1", "s2"]
    assert snips[0].requires == ["numpy", "pyuca"]
    assert snips[1].expect_error == "TypeError"
    updated = replace_runnable_snippet(md, "s1", "print(42)")
    assert parse_runnable_snippets(updated)[0].code.strip() == "print(42)"
    assert "# non-runnable" in updated
    assert parse_runnable_snippets(updated)[1].code.strip() == '1 + "a"'


def test_parse_runnable_snippets_attribute_order_crlf_and_errors() -> None:
    md = (
        "# Heading\r\n"
        '```python runnable expect_error="ValueError" requires="numpy, pyuca" id="s-order"\r\n'
        "int('bad')\r\n"
        "```\r\n"
        '```python\r\nprint("ignored")\r\n```\r\n'
        '```python runnable id="s-min"\r\n'
        "x = 1\r\n"
        "y = 2\r\n"
        "```"
    )
    snips = parse_runnable_snippets(md)
    assert len(snips) == 2
    assert snips[0].id == "s-order"
    assert snips[0].requires == ["numpy", "pyuca"]
    assert snips[0].expect_error == "ValueError"
    assert snips[0].code == "int('bad')"
    assert snips[1].id == "s-min"
    assert snips[1].requires == []
    assert snips[1].expect_error is None
    assert snips[1].code == "x = 1\ny = 2"

    updated = replace_runnable_snippet(md, "s-order", "int('worse')\r\n")
    assert "\r\n" in updated
    assert parse_runnable_snippets(updated)[0].code == "int('worse')"

    with pytest.raises(ValueError):
        replace_runnable_snippet(md, "does-not-exist", "pass")

    bad_md = '```python runnable requires="numpy"\nimport numpy\n```\n'
    with pytest.raises(ValueError):
        parse_runnable_snippets(bad_md)

    sanitized = downgrade_malformed_runnable_fences(bad_md + '```python runnable id="ok"\nx = 1\n```\n')
    assert "```python\nimport numpy\n```\n" in sanitized
    assert [s.id for s in parse_runnable_snippets(sanitized)] == ["ok"]

    downgraded = downgrade_runnable_snippet(sanitized, "ok")
    assert parse_runnable_snippets(downgraded) == []
    assert "x = 1" in downgraded
    with pytest.raises(ValueError):
        downgrade_runnable_snippet(downgraded, "missing")


def test_write_drill_toml_roundtrip_with_triple_quotes_and_unicode(tmp_path: Path) -> None:  # Review Focus #4
    drill = DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": "ch04-01",
                "title": "Café",
                "concept_tag": "unicode-norm",
                "archetype": "implement",
                "difficulty": 2,
                "book_section": "Normalizing",
            },
            "prompt": {
                "statement": 'Compare `"café"` and `"cafe\\u0301"`.',
                "hints": ["Use unicodedata.normalize"],
            },
            "code": {
                "starter_code": 'def f():\n    """Docstring with \\n and café."""\n    pass\n',
                "solution_code": (
                    'def f():\n    """Docstring with \\n and cafe\\u0301."""\n    return "café"\n'
                ),
                "test_code": ">>> f()\n'café'\n",
            },
        }
    )
    out = tmp_path / "01-norm.toml"
    returned = write_drill_toml(drill, out)
    assert returned == out
    raw = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "predict" not in raw and "ast_rules" not in raw and "inspect" not in raw
    reloaded = DrillSpec.model_validate(raw)
    assert reloaded == drill


def test_write_drill_toml_predict_and_refactor_roundtrip(tmp_path: Path) -> None:
    predict_drill = DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": "ch01-02",
                "title": "Predict Aliasing",
                "concept_tag": "aliasing",
                "archetype": "predict",
                "difficulty": 2,
                "book_section": "References",
            },
            "prompt": {"statement": "What happens?"},
            "predict": {
                "snippet": "a = [1]\nb = a\nb.append(2)\nprint(a)\n",
                "question": "Output?",
                "answer_mode": "exact_output",
                "expected_output": "[1, 2]",
                "explanation": "a and b alias the same list.",
            },
        }
    )
    pred_path = write_drill_toml(predict_drill, tmp_path / "drills" / "02-predict.toml")
    pred_raw = tomllib.loads(pred_path.read_text(encoding="utf-8"))
    assert "code" not in pred_raw and "ast_rules" not in pred_raw
    assert DrillSpec.model_validate(pred_raw) == predict_drill

    refactor_drill = DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": "ch01-03",
                "title": "Use ListComp",
                "concept_tag": "listcomps",
                "archetype": "refactor",
                "difficulty": 1,
                "book_section": "Comprehensions",
            },
            "prompt": {"statement": "Refactor to listcomp."},
            "code": {
                "starter_code": "def sq(n):\n    out = []\n    for i in range(n):\n        out.append(i * i)\n    return out\n",
                "solution_code": "def sq(n):\n    return [i * i for i in range(n)]\n",
                "test_code": ">>> sq(3)\n[0, 1, 4]\n",
            },
            "ast_rules": {
                "require_nodes": ["ListComp"],
                "forbid_nodes": ["For"],
                "require_keyword_args": [{"call": "open", "kwarg": "encoding"}],
            },
        }
    )
    ref_path = write_drill_toml(refactor_drill, tmp_path / "drills" / "03-refactor.toml")
    ref_raw = tomllib.loads(ref_path.read_text(encoding="utf-8"))
    assert DrillSpec.model_validate(ref_raw) == refactor_drill


def test_write_book_toml_and_chapter_pack_roundtrip(tmp_path: Path) -> None:
    book = BookMeta(
        id="sample-book",
        title="Sample Book",
        profile="generic-python",
        optional_packages=["numpy"],
        chapters=["ch01-sample-basics", "ch02-data-model"],
    )
    book_path = write_book_toml(book, tmp_path)
    assert book_path == tmp_path / "book.toml"
    reloaded_book = BookMeta.model_validate(tomllib.loads(book_path.read_text(encoding="utf-8")))
    assert reloaded_book == book

    chapter = ChapterMeta(
        id="ch01",
        number=1,
        title="Sample Basics",
        slug="sample-basics",
        source_file="1. Sample Basics _ Book.pdf",
        concepts=[
            ConceptSpec(tag="basics", title="Basics", prerequisites=[]),
            ConceptSpec(tag="tuples", title="Tuples", prerequisites=["basics"]),
        ],
        drills=["01-box.toml"],
    )
    drill = DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": "ch01-01",
                "title": "Box",
                "concept_tag": "basics",
                "archetype": "implement",
                "difficulty": 1,
                "book_section": "Boxes",
            },
            "prompt": {"statement": "Implement Box."},
            "code": {
                "starter_code": "class Box:\n    pass\n",
                "solution_code": "class Box:\n    def __len__(self):\n        return 0\n",
                "test_code": ">>> len(Box())\n0\n",
            },
        }
    )
    lesson_md = '# Chapter 1\n\n```python runnable id="ch01-ex01"\nprint("hi")\n```\n'

    ch_dir = write_chapter_pack(chapter, lesson_md, [("01-box.toml", drill)], tmp_path)
    assert ch_dir == tmp_path / "chapters" / "ch01-sample-basics"
    chapter_toml_text = (ch_dir / "chapter.toml").read_text(encoding="utf-8")
    assert chapter_toml_text.index("drills") < chapter_toml_text.index("concepts")
    reloaded_chapter = ChapterMeta.model_validate(tomllib.loads(chapter_toml_text))
    assert reloaded_chapter == chapter
    assert reloaded_chapter.drills == ["01-box.toml"]
    assert parse_runnable_snippets((ch_dir / "lesson.md").read_text(encoding="utf-8"))[0].id == "ch01-ex01"
    reloaded_drill = DrillSpec.model_validate(
        tomllib.loads((ch_dir / "drills" / "01-box.toml").read_text(encoding="utf-8"))
    )
    assert reloaded_drill == drill

    # When slug already starts with '<id>-' (as from discovery.py), do not double the prefix.
    chapter_prefixed = ChapterMeta(
        id="ch02",
        number=2,
        title="Data Model",
        slug="ch02-data-model",
        source_file="2. Data Model _ Book.pdf",
        concepts=[ConceptSpec(tag="dunders", title="Dunders", prerequisites=[])],
        drills=["01-box.toml"],
    )
    ch2_dir = write_chapter_pack(chapter_prefixed, lesson_md, [("01-box.toml", drill)], tmp_path)
    assert ch2_dir == tmp_path / "chapters" / "ch02-data-model"


def test_write_chapter_pack_removes_orphaned_drill_tomls(tmp_path: Path) -> None:
    chapter = ChapterMeta(
        id="ch01",
        number=1,
        title="Sample Basics",
        slug="ch01-sample-basics",
        source_file="1. Sample Basics _ Book.pdf",
        concepts=[ConceptSpec(tag="basics", title="Basics", prerequisites=[])],
        drills=["01-box.toml"],
    )
    drill = DrillSpec.model_validate(
        {
            "schema_version": 1,
            "meta": {
                "id": "ch01-01-box",
                "title": "Box",
                "concept_tag": "basics",
                "archetype": "implement",
                "difficulty": 1,
                "book_section": "Boxes",
            },
            "prompt": {"statement": "Implement Box."},
            "code": {
                "starter_code": "class Box:\n    pass\n",
                "solution_code": "class Box:\n    def __len__(self):\n        return 0\n",
                "test_code": ">>> len(Box())\n0\n",
            },
        }
    )
    ch_dir = write_chapter_pack(chapter, "# Ch1\n", [("01-box.toml", drill)], tmp_path)
    stale_file = ch_dir / "drills" / "99-stale-orphan.toml"
    stale_file.write_text("schema_version = 1\n", encoding="utf-8")
    assert stale_file.is_file()

    write_chapter_pack(chapter, "# Ch1\n", [("01-box.toml", drill)], tmp_path)
    assert not stale_file.exists()
    assert (ch_dir / "drills" / "01-box.toml").is_file()
