"""Tests for reusable PDF discovery and font-aware PyMuPDF extraction."""

from pathlib import Path

import pymupdf
import pytest

from packgen.discovery import parse_chapter_selection, scan_pdf_dir
from packgen.extractor import extract_chapter, render_ir_markdown, write_ir
from packgen.schemas import ChapterIR


def test_parse_chapter_selection() -> None:
    assert parse_chapter_selection("1-4,7") == {1, 2, 3, 4, 7}
    assert parse_chapter_selection("1-4,6") == {1, 2, 3, 4, 6}
    assert parse_chapter_selection(" 3 , 1-2 ") == {1, 2, 3}
    assert parse_chapter_selection(None) is None
    assert parse_chapter_selection("   ") is None

    with pytest.raises(ValueError):
        parse_chapter_selection("4-2")
    with pytest.raises(ValueError):
        parse_chapter_selection("0")
    with pytest.raises(ValueError):
        parse_chapter_selection("abc")


def test_scan_pdf_dir_skips_index_and_sorts_numerically(tmp_path: Path) -> None:
    for name in [
        "10. Tenth _ My Book.pdf",
        "2. Second _ My Book.pdf",
        "1. First _ My Book.pdf",
        "Index _ My Book.pdf",
        "Preface _ My Book.pdf",
    ]:
        doc = pymupdf.open()
        doc.new_page()
        doc.save(tmp_path / name)
        doc.close()

    manifest = scan_pdf_dir(tmp_path)
    assert [c.number for c in manifest.chapters] == [1, 2, 10]
    assert [c.slug for c in manifest.chapters] == [
        "ch01-first",
        "ch02-second",
        "ch10-tenth",
    ]
    assert manifest.skipped_files == ["Index _ My Book.pdf", "Preface _ My Book.pdf"]
    assert manifest.title == "My Book"
    assert manifest.id == "my-book"
    assert all(c.page_count == 1 for c in manifest.chapters)


def test_scan_pdf_dir_generic_filenames_and_title_metadata_recovery(tmp_path: Path) -> None:
    doc1 = pymupdf.open()
    doc1.new_page()
    doc1.new_page()
    doc1.set_metadata({"title": "14. Inheritance: For Better or for Worse | Sample Book"})
    doc1.save(tmp_path / "14. Inheritance_ For Better or for Worse _ Sample Book.pdf")
    doc1.close()

    doc2 = pymupdf.open()
    doc2.new_page()
    doc2.save(tmp_path / "ch02_data_structures.pdf")
    doc2.close()

    manifest = scan_pdf_dir(tmp_path)
    assert [c.number for c in manifest.chapters] == [2, 14]
    assert manifest.chapters[0].title == "data structures"
    assert manifest.chapters[0].slug == "ch02-data-structures"
    assert manifest.chapters[1].title == "Inheritance: For Better or for Worse"
    assert manifest.chapters[1].slug == "ch14-inheritance-for-better-or-for-worse"
    assert manifest.chapters[1].page_count == 2
    assert manifest.title == "Sample Book"


def test_scan_pdf_dir_book_source_toml_override(tmp_path: Path) -> None:
    for name in ["alpha.pdf", "beta.pdf", "extra_appendix.pdf"]:
        doc = pymupdf.open()
        doc.new_page()
        doc.save(tmp_path / name)
        doc.close()

    (tmp_path / "book-source.toml").write_text(
        'id = "custom-sys"\n'
        'title = "Custom Systems Book"\n'
        'skip_patterns = ["extra_"]\n'
        'chapters = ["beta.pdf", "alpha.pdf"]\n',
        encoding="utf-8",
    )

    manifest = scan_pdf_dir(tmp_path)
    assert manifest.id == "custom-sys"
    assert manifest.title == "Custom Systems Book"
    assert [c.source_file for c in manifest.chapters] == ["beta.pdf", "alpha.pdf"]
    assert [c.number for c in manifest.chapters] == [1, 2]
    assert manifest.skipped_files == ["extra_appendix.pdf"]


def test_extractor_dehyphenates_strips_headers_and_stitches_cross_page_code(tmp_path: Path) -> None:
    # Review Focus #3: header stripping BEFORE stitching, indentation recovery, U+2010 vs ASCII '-'
    pdf_path = tmp_path / "1. Sample _ Test Book.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 30), "Sample Book Header", fontsize=8)
    p1.insert_text((50, 80), "1. Sample", fontsize=18)
    tw = pymupdf.TextWriter(p1.rect)
    cjk_font = pymupdf.Font("cjk")
    tw.append((50, 120), "Python fea\u2010", font=cjk_font, fontsize=11)
    tw.append((50, 136), "tures f-string syntax and soft\u00ad", font=cjk_font, fontsize=11)
    tw.append((50, 152), "ware dunder-getitem.", font=cjk_font, fontsize=11)
    tw.write_text(p1)
    p1.insert_text((50, 220), "MAGIC AND DUNDER", fontsize=9)
    p1.insert_text((70, 720), "class Deck:", fontname="cour", fontsize=10)
    p1.insert_text((90, 735), "def __len__(self):", fontname="cour", fontsize=10)
    p1.insert_text((50, 770), "Test Book Footer - 1", fontsize=8)

    p2 = doc.new_page()
    p2.insert_text((50, 30), "Sample Book Header", fontsize=8)
    p2.insert_text((110, 80), "return 52", fontname="cour", fontsize=10)
    p2.insert_text((50, 770), "Test Book Footer - 2", fontsize=8)
    doc.save(pdf_path)
    doc.close()

    manifest = scan_pdf_dir(tmp_path)
    ir = extract_chapter(manifest.chapters[0], tmp_path)
    md = render_ir_markdown(ir)

    assert "features" in md and "fea\u2010" not in md
    assert "software" in md and "\u00ad" not in md
    assert "f-string" in md
    assert "dunder-getitem" in md
    assert "Sample Book Header" not in md
    assert "Test Book Footer" not in md
    assert "<!-- section: S01 | pages: 1-2 -->" in md

    sidebar_blocks = [b for s in ir.sections for b in s.blocks if b.kind == "sidebar"]
    assert any("MAGIC AND DUNDER" in b.text for b in sidebar_blocks)

    code_blocks = [b for s in ir.sections for b in s.blocks if b.kind in ("code", "doctest")]
    assert len(code_blocks) == 1
    assert code_blocks[0].text == "class Deck:\n    def __len__(self):\n        return 52"

    work_dir = tmp_path / ".work"
    json_path, md_path = write_ir(ir, work_dir)
    assert json_path == work_dir / "ir" / f"{ir.chapter.slug}.json"
    assert md_path == work_dir / "ir" / f"{ir.chapter.slug}.md"
    assert json_path.is_file() and md_path.is_file()
    reloaded = ChapterIR.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert reloaded == ir


def test_extractor_preserves_u2010_inside_code_and_upgrades_stitched_doctest(tmp_path: Path) -> None:
    pdf_path = tmp_path / "2. Doctests _ Test Book.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 30), "Chapter 2 Header", fontsize=8)
    p1.insert_text((50, 80), "Doctest Section", fontsize=18)
    p1.insert_text((50, 120), "Some explanatory body prose here to set modal size.", fontsize=11)
    p1.insert_htmlbox(
        (70, 700, 400, 760),
        '<pre style="font-family:monospace;font-size:10pt">s = """a&#8208;\nb"""</pre>',
    )
    p2 = doc.new_page()
    p2.insert_text((50, 30), "Chapter 2 Header", fontsize=8)
    p2.insert_text((70, 80), ">>> len(s)", fontname="cour", fontsize=10)
    p2.insert_text((70, 95), "4", fontname="cour", fontsize=10)
    doc.save(pdf_path)
    doc.close()

    manifest = scan_pdf_dir(tmp_path)
    ir = extract_chapter(manifest.chapters[0], tmp_path)
    code_blocks = [b for s in ir.sections for b in s.blocks if b.kind in ("code", "doctest")]
    assert len(code_blocks) == 1
    assert code_blocks[0].kind == "doctest"
    assert "a\u2010\nb" in code_blocks[0].text
    assert ">>> len(s)" in code_blocks[0].text


@pytest.mark.skipif(
    not Path("1. The Python Data Model _ Fluent Python, 2nd Edition.pdf").exists(),
    reason="local PDF absent",
)
def test_smoke_extract_real_fluent_python_ch1() -> None:
    manifest = scan_pdf_dir(Path("."))
    assert len(manifest.chapters) == 24
    assert any("Index" in f for f in manifest.skipped_files)
    assert manifest.title == "Fluent Python, 2nd Edition"
    ch14 = next(c for c in manifest.chapters if c.number == 14)
    assert ch14.title == "Inheritance: For Better or for Worse"

    ir = extract_chapter(manifest.chapters[0], Path("."))
    md = render_ir_markdown(ir)
    assert "FrenchDeck" in md and "fea\u2010" not in md
    assert "f-string" in md
    assert "dunder-getitem" in md
    assert len(ir.sections) >= 4
    assert "<!-- section: S01 |" in md
    # Verify FrenchDeck class across p3->p4 break was stitched into one block
    french_blocks = [
        b
        for s in ir.sections
        for b in s.blocks
        if b.kind in ("code", "doctest") and "class FrenchDeck:" in b.text
    ]
    assert len(french_blocks) == 1
    assert "def __len__(self):" in french_blocks[0].text
    assert "def __getitem__(self, position):" in french_blocks[0].text
