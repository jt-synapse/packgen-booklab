"""Font-aware PyMuPDF textbook extractor with de-hyphenation and cross-page code stitching."""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pymupdf

from packgen.schemas import ChapterIR, DiscoveredChapter, IRBlock, IRSection

_MONO_FONT_TOKENS = ("mono", "cour", "consolas", "inconsolata", "menlo", "code")
_SIDEBAR_SINGLE_WORDS = {"NOTE", "TIP", "WARNING", "CAUTION", "IMPORTANT"}
_LIST_MARKER_RE = re.compile(r"^(?:[•◦▪‣\-*]|\d+[.)])\s+\S")
_DEHYPHENATE_RE = re.compile(r"[\u2010\u00ad]\s*\n\s*")
_TERMINAL_PUNCT = (".", "!", "?", ":", "”", "’", '"', "'", ")")
_PROSE_FALLBACK_PUNCT = set("—–“”‘’•◦▪‣…")


@dataclass
class _RawLine:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    page_height: float
    text: str
    is_mono: bool
    is_bold: bool
    dominant_size: float
    max_size: float
    span_sizes: list[tuple[float, int, bool]]


@dataclass
class _CodeLine:
    page: int
    x0: float
    y0: float
    font_size: float
    raw_text: str


@dataclass
class _DraftBlock:
    kind: Literal["heading", "paragraph", "code", "doctest", "sidebar", "list"]
    page: int
    page_end: int
    level: int | None = None
    lines: list[str] = field(default_factory=list)
    code_lines: list[_CodeLine] = field(default_factory=list)
    last_y0: float = 0.0
    last_size: float = 12.0
    last_raw_line: str = ""
    sidebar_open: bool = False


def _is_mono_span(span: dict[str, Any]) -> bool:
    flags = int(span.get("flags", 0))
    font = str(span.get("font", "")).lower()
    return bool(flags & 8) or any(token in font for token in _MONO_FONT_TOKENS)


def _is_bold_span(span: dict[str, Any]) -> bool:
    flags = int(span.get("flags", 0))
    font = str(span.get("font", "")).lower()
    return bool(flags & 16) or any(
        token in font for token in ("bold", "black", "heavy", "semibold", "demi")
    )


def _is_mono_line(non_ws_spans: list[dict[str, Any]]) -> bool:
    """Return True when a line is monospace (allowing rare non-ASCII fallback glyphs)."""
    mono_chars = 0
    total_chars = 0
    for span in non_ws_spans:
        text = str(span.get("text", "")).strip()
        if not text:
            continue
        total_chars += len(text)
        if _is_mono_span(span):
            mono_chars += len(text)
        else:
            # Any ASCII or prose punctuation in a non-mono font means inline code in prose.
            if any(ord(ch) <= 127 or ch in _PROSE_FALLBACK_PUNCT for ch in text):
                return False
    return total_chars > 0 and (mono_chars / total_chars) >= 0.75


def _extract_raw_pages(doc: pymupdf.Document) -> list[list[_RawLine]]:
    """Extract ordered line records per page from PyMuPDF span metadata."""
    pages: list[list[_RawLine]] = []
    for page_idx, page in enumerate(doc, start=1):
        page_height = float(page.rect.height)
        page_lines: list[_RawLine] = []
        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                raw_text = "".join(str(s.get("text", "")) for s in spans)
                if not raw_text.strip():
                    continue
                non_ws_spans = [s for s in spans if str(s.get("text", "")).strip()]
                if not non_ws_spans:
                    continue

                is_mono = _is_mono_line(non_ws_spans)
                bold_chars = sum(
                    len(str(s.get("text", "")).strip())
                    for s in non_ws_spans
                    if _is_bold_span(s)
                )
                total_chars = sum(len(str(s.get("text", "")).strip()) for s in non_ws_spans)
                is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.75

                size_weights: Counter[float] = Counter()
                span_sizes: list[tuple[float, int, bool]] = []
                for s in non_ws_spans:
                    sz = round(float(s.get("size", 12.0)), 1)
                    wt = len(str(s.get("text", "")).strip())
                    size_weights[sz] += wt
                    span_sizes.append((sz, wt, _is_mono_span(s)))

                dominant_size = size_weights.most_common(1)[0][0]
                max_size = max(sz for sz, _, _ in span_sizes)
                x0, y0, x1, y1 = (float(v) for v in line["bbox"])
                page_lines.append(
                    _RawLine(
                        page=page_idx,
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        page_height=page_height,
                        text=raw_text,
                        is_mono=is_mono,
                        is_bold=is_bold,
                        dominant_size=dominant_size,
                        max_size=max_size,
                        span_sizes=span_sizes,
                    )
                )
        pages.append(_relocate_trailing_superscripts(page_lines))
    return pages


def _relocate_trailing_superscripts(page_lines: list[_RawLine]) -> list[_RawLine]:
    """Move out-of-order tiny trailing footnote markers back to their visual y-band."""
    if len(page_lines) < 2:
        return page_lines
    ordered: list[_RawLine] = []
    max_y0 = page_lines[0].y0
    for ln in page_lines:
        compact = " ".join(ln.text.split())
        if len(compact) <= 4 and ln.y0 < max_y0 - 50.0:
            insert_at = len(ordered)
            for idx, existing in enumerate(ordered):
                if existing.y0 <= ln.y0 + 4.0:
                    insert_at = idx + 1
            ordered.insert(insert_at, ln)
        else:
            ordered.append(ln)
            max_y0 = max(max_y0, ln.y0)
    return ordered


def _has_y_cluster(items: list[tuple[int, float, bool]], min_pages: int) -> bool:
    """Return True if at least min_pages occurrences sit within +-8pt vertically."""
    for _, anchor_y, _ in items:
        pages_in_cluster = {page for page, y, _ in items if abs(y - anchor_y) <= 8.0}
        if len(pages_in_cluster) >= min_pages:
            return True
    return False


def _find_repeated_header_footer_keys(pages: list[list[_RawLine]]) -> set[tuple[int, int]]:
    """Identify (page_idx_0based, line_idx) pairs belonging to repeated running headers/footers."""
    n_pages = len(pages)
    if n_pages < 2:
        return set()

    threshold = max(2, math.ceil(0.30 * n_pages))
    mono_threshold = max(2, math.ceil(0.50 * n_pages))
    candidates: dict[tuple[str, str], list[tuple[int, float, bool, int]]] = defaultdict(list)

    for page_idx0, page_lines in enumerate(pages):
        for line_idx, line in enumerate(page_lines):
            compact = " ".join(line.text.split())
            if not compact or len(compact) > 120:
                continue
            band_limit = min(72.0, line.page_height * 0.10)
            if line.y0 < band_limit:
                band = "top"
            elif line.y1 > line.page_height - band_limit:
                band = "bottom"
            else:
                continue

            norm_text = re.sub(r"\d+", "#", compact)
            candidates[(band, norm_text)].append((page_idx0, line.y0, line.is_mono, line_idx))

    stripped: set[tuple[int, int]] = set()
    for items in candidates.values():
        distinct_pages = {p for p, _, _, _ in items}
        if len(distinct_pages) < threshold:
            continue
        all_mono = all(is_mono for _, _, is_mono, _ in items)
        req_pages = mono_threshold if all_mono else threshold
        if len(distinct_pages) < req_pages:
            continue
        y_items = [(p, y, m) for p, y, m, _ in items]
        if not _has_y_cluster(y_items, req_pages):
            continue
        for page_idx0, _, _, line_idx in items:
            stripped.add((page_idx0, line_idx))
    return stripped


def _compute_modal_body_size(
    pages: list[list[_RawLine]],
    stripped_keys: set[tuple[int, int]],
) -> float:
    """Compute character-weighted modal body font size from surviving body spans."""
    prose_weights: Counter[float] = Counter()
    all_weights: Counter[float] = Counter()
    for page_idx0, page_lines in enumerate(pages):
        for line_idx, line in enumerate(page_lines):
            if (page_idx0, line_idx) in stripped_keys:
                continue
            for sz, wt, is_mono in line.span_sizes:
                all_weights[sz] += wt
                if not is_mono:
                    prose_weights[sz] += wt

    target = prose_weights if prose_weights else all_weights
    if not target:
        return 12.0
    return target.most_common(1)[0][0]


def _is_sidebar_heading(clean_text: str, line: _RawLine, body_size: float) -> bool:
    """Detect short ALL-CAPS sidebar headings and O'Reilly admonition labels."""
    if not any(ch.isalpha() for ch in clean_text) or clean_text != clean_text.upper():
        return False
    words = clean_text.split()
    if 2 <= len(words) <= 12 and len(clean_text) <= 80:
        return True
    return bool(
        len(words) == 1
        and clean_text in _SIDEBAR_SINGLE_WORDS
        and (line.is_bold or line.dominant_size < body_size)
    )


def _dehyphenate_prose(text: str) -> str:
    """Strip Unicode U+2010 and soft hyphen U+00AD before newlines while keeping ASCII '-'."""
    cleaned = _DEHYPHENATE_RE.sub("", text)
    cleaned = cleaned.replace("\xa0", " ")
    return re.sub(r"\s*\n\s*", " ", cleaned).strip()


def _dehyphenate_preserving_paragraphs(chunks: list[str]) -> str:
    """De-hyphenate separate prose chunks joined by blank lines."""
    rendered = [_dehyphenate_prose(chunk) for chunk in chunks if chunk.strip()]
    return "\n\n".join(part for part in rendered if part)


def _reconstruct_code_block(code_lines: list[_CodeLine]) -> tuple[Literal["code", "doctest"], str]:
    """Reconstruct indentation from x0 offsets and classify code vs doctest."""
    if not code_lines:
        return "code", ""

    sizes = sorted(cl.font_size for cl in code_lines)
    median_size = sizes[len(sizes) // 2]
    char_width = max(3.5, 0.6 * median_size)
    min_x0 = min(cl.x0 for cl in code_lines)

    # Cluster distinct x0 margins above min_x0 while ignoring tiny layout jitter.
    sig_x0s = sorted(cl.x0 for cl in code_lines if (cl.x0 - min_x0) > 1.2 * char_width)
    clustered_levels: list[float] = [min_x0]
    for x in sig_x0s:
        if x - clustered_levels[-1] > 0.8 * char_width:
            clustered_levels.append(x)

    step_pt = 4.0 * char_width
    if len(clustered_levels) >= 2:
        diffs = [
            clustered_levels[i + 1] - clustered_levels[i]
            for i in range(len(clustered_levels) - 1)
            if (clustered_levels[i + 1] - clustered_levels[i]) >= 1.5 * char_width
        ]
        if diffs:
            min_diff = min(diffs)
            if 2.0 * char_width <= min_diff <= 4.5 * char_width:
                step_pt = min_diff

    rendered_lines: list[str] = []
    prev_line: _CodeLine | None = None
    for cl in code_lines:
        if prev_line is not None and cl.page == prev_line.page:
            dy = cl.y0 - prev_line.y0
            if 2.1 * median_size <= dy <= 4.5 * median_size:
                rendered_lines.append("")

        raw_no_tabs = cl.raw_text.rstrip().replace("\t", "    ")
        text_spaces = len(raw_no_tabs) - len(raw_no_tabs.lstrip(" "))
        content = raw_no_tabs.lstrip(" ")
        dx = cl.x0 - min_x0
        x0_spaces = 0 if dx <= 1.2 * char_width else round(dx / step_pt) * 4
        rendered_lines.append((" " * (x0_spaces + text_spaces)) + content)
        prev_line = cl

    text = "\n".join(rendered_lines)
    is_doctest = any(line.lstrip().startswith(">>>") for line in rendered_lines)
    return ("doctest" if is_doctest else "code"), text


def _append_line_to_drafts(
    drafts: list[_DraftBlock],
    line: _RawLine,
    page_num: int,
    body_size: float,
) -> None:
    """Classify one surviving line and append or stitch it onto drafts."""
    prev = drafts[-1] if drafts else None
    if line.is_mono:
        cl = _CodeLine(
            page=page_num,
            x0=line.x0,
            y0=line.y0,
            font_size=line.dominant_size,
            raw_text=line.text,
        )
        if prev is not None and prev.kind in ("code", "doctest"):
            prev.code_lines.append(cl)
            prev.page_end = page_num
            prev.last_y0 = line.y0
            return
        drafts.append(
            _DraftBlock(
                kind="code",
                page=page_num,
                page_end=page_num,
                code_lines=[cl],
                last_y0=line.y0,
            )
        )
        return

    compact = " ".join(line.text.split()).replace("\xa0", " ")
    is_heading = (
        line.max_size >= body_size * 1.18
        or (line.is_bold and line.dominant_size > body_size * 1.08)
    ) and len(compact) <= 160

    if is_heading:
        level = 1 if line.max_size >= body_size * 1.55 else 2
        if (
            prev is not None
            and prev.kind == "heading"
            and prev.page == page_num
            and prev.level == level
            and -4.0 <= (line.y0 - prev.last_y0) <= line.max_size * 1.8
        ):
            prev.lines.append(line.text.strip())
            prev.last_y0 = line.y0
            prev.last_size = line.max_size
            return
        drafts.append(
            _DraftBlock(
                kind="heading",
                page=page_num,
                page_end=page_num,
                level=level,
                lines=[line.text.strip()],
                last_y0=line.y0,
                last_size=line.max_size,
            )
        )
        return

    if _is_sidebar_heading(compact, line, body_size):
        drafts.append(
            _DraftBlock(
                kind="sidebar",
                page=page_num,
                page_end=page_num,
                lines=[compact],
                last_y0=line.y0,
                last_size=line.dominant_size,
                sidebar_open=True,
            )
        )
        return

    if (
        prev is not None
        and prev.kind == "sidebar"
        and prev.sidebar_open
        and prev.page == page_num
        and 0.85 * body_size <= line.dominant_size <= body_size * 0.93
    ):
        dy = line.y0 - prev.last_y0
        if dy < -4.0 or dy > 2.3 * line.dominant_size or len(prev.lines) == 1:
            prev.lines.append(line.text.strip())
        else:
            prev.lines[-1] = f"{prev.lines[-1]}\n{line.text.strip()}"
        prev.page_end = page_num
        prev.last_y0 = line.y0
        prev.last_size = line.dominant_size
        return

    if prev is not None and prev.kind == "sidebar":
        prev.sidebar_open = False

    if _LIST_MARKER_RE.match(compact):
        if prev is not None and prev.kind == "list" and prev.page == page_num:
            prev.lines.append(line.text.strip())
            prev.last_y0 = line.y0
            prev.last_size = line.dominant_size
            return
        drafts.append(
            _DraftBlock(
                kind="list",
                page=page_num,
                page_end=page_num,
                lines=[line.text.strip()],
                last_y0=line.y0,
                last_size=line.dominant_size,
            )
        )
        return

    raw_stripped = line.text.strip()
    if prev is not None and prev.kind == "paragraph":
        same_page = prev.page_end == page_num
        dy = line.y0 - prev.last_y0
        same_para_dy = same_page and (-4.0 <= dy <= 2.3 * line.dominant_size)
        cross_page_cont = (
            not same_page
            and bool(prev.last_raw_line)
            and (
                prev.last_raw_line.endswith(("\u2010", "\u00ad"))
                or not prev.last_raw_line.rstrip().endswith(_TERMINAL_PUNCT)
            )
        )
        if same_para_dy or cross_page_cont:
            prev.lines.append(raw_stripped)
            prev.page_end = page_num
            prev.last_y0 = line.y0
            prev.last_size = line.dominant_size
            prev.last_raw_line = raw_stripped
            return

    drafts.append(
        _DraftBlock(
            kind="paragraph",
            page=page_num,
            page_end=page_num,
            lines=[raw_stripped],
            last_y0=line.y0,
            last_size=line.dominant_size,
            last_raw_line=raw_stripped,
        )
    )


def _build_draft_blocks(
    pages: list[list[_RawLine]],
    stripped_keys: set[tuple[int, int]],
    body_size: float,
) -> list[_DraftBlock]:
    """Classify surviving lines into draft blocks and stitch cross-page code/prose."""
    drafts: list[_DraftBlock] = []
    for page_idx0, page_lines in enumerate(pages):
        page_num = page_idx0 + 1
        for line_idx, line in enumerate(page_lines):
            if (page_idx0, line_idx) not in stripped_keys:
                _append_line_to_drafts(drafts, line, page_num, body_size)
    return drafts


def _finalize_sections(chapter: DiscoveredChapter, drafts: list[_DraftBlock]) -> list[IRSection]:
    """Convert finalized draft blocks into ordered IRSection objects."""
    sections: list[IRSection] = []
    current_section: IRSection | None = None
    sec_counter = 0

    def _new_section(heading: str, level: int, page: int) -> IRSection:
        nonlocal sec_counter
        sec_counter += 1
        return IRSection(
            id=f"S{sec_counter:02d}",
            heading=heading,
            level=level,
            page_start=page,
            page_end=page,
            blocks=[],
        )

    for draft in drafts:
        if draft.kind == "heading":
            heading_text = _dehyphenate_prose("\n".join(draft.lines))
            if not heading_text:
                continue
            current_section = _new_section(heading_text, draft.level or 1, draft.page)
            sections.append(current_section)
            continue

        if current_section is None:
            current_section = _new_section(chapter.title, 1, draft.page)
            sections.append(current_section)

        if draft.kind in ("code", "doctest"):
            code_kind, code_text = _reconstruct_code_block(draft.code_lines)
            if not code_text.strip():
                continue
            block = IRBlock(kind=code_kind, text=code_text, page=draft.page, level=None)
        elif draft.kind == "sidebar":
            text = _dehyphenate_preserving_paragraphs(draft.lines)
            if not text:
                continue
            block = IRBlock(kind="sidebar", text=text, page=draft.page, level=None)
        elif draft.kind == "list":
            items = [_dehyphenate_prose(ln) for ln in draft.lines if ln.strip()]
            text = "\n".join(items)
            if not text:
                continue
            block = IRBlock(kind="list", text=text, page=draft.page, level=None)
        else:
            text = _dehyphenate_prose("\n".join(draft.lines))
            if not text:
                continue
            block = IRBlock(kind="paragraph", text=text, page=draft.page, level=None)

        current_section.blocks.append(block)
        current_section.page_end = max(current_section.page_end, draft.page_end)

    return sections


def extract_chapter(chapter: DiscoveredChapter, pdf_dir: Path) -> ChapterIR:
    """Extract a structured, de-hyphenated ChapterIR from a discovered chapter PDF."""
    pdf_path = Path(pdf_dir) / chapter.source_file
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Chapter PDF not found: {pdf_path}")

    with pymupdf.open(pdf_path) as doc:
        pages = _extract_raw_pages(doc)

    stripped_keys = _find_repeated_header_footer_keys(pages)
    body_size = _compute_modal_body_size(pages, stripped_keys)
    drafts = _build_draft_blocks(pages, stripped_keys, body_size)
    sections = _finalize_sections(chapter, drafts)
    return ChapterIR(chapter=chapter, sections=sections)


def render_ir_markdown(ir: ChapterIR) -> str:
    """Render ChapterIR as Markdown with <!-- section: S01 | pages: 1-3 --> slice markers."""
    chunks: list[str] = []
    for section in ir.sections:
        marker = f"<!-- section: {section.id} | pages: {section.page_start}-{section.page_end} -->"
        hashes = "#" * max(1, min(section.level, 6))
        sec_lines = [marker, f"{hashes} {section.heading}"]
        for block in section.blocks:
            if block.kind == "heading":
                b_hashes = "#" * max(1, min(block.level or 3, 6))
                sec_lines.append(f"\n{b_hashes} {block.text}")
            elif block.kind in ("code", "doctest"):
                sec_lines.append(f"\n```python\n{block.text}\n```")
            elif block.kind == "sidebar":
                quoted = "\n".join(
                    f"> {ln}" if ln else ">" for ln in block.text.splitlines()
                )
                sec_lines.append(f"\n{quoted}")
            else:
                sec_lines.append(f"\n{block.text}")
        chunks.append("\n".join(sec_lines))
    return "\n\n".join(chunks) + ("\n" if chunks else "")


def write_ir(ir: ChapterIR, work_dir: Path) -> tuple[Path, Path]:
    """Persist ChapterIR JSON and section-marked Markdown under <work_dir>/ir/."""
    ir_dir = Path(work_dir) / "ir"
    ir_dir.mkdir(parents=True, exist_ok=True)
    json_path = ir_dir / f"{ir.chapter.slug}.json"
    md_path = ir_dir / f"{ir.chapter.slug}.md"
    json_path.write_text(ir.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_ir_markdown(ir), encoding="utf-8")
    return json_path, md_path
