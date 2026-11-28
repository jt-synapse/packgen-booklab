"""Reusable textbook PDF folder discovery, metadata recovery, and chapter selection."""

import re
import tomllib
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf

from packgen.schemas import BookManifest, DiscoveredChapter

_DEFAULT_SKIP_RE = re.compile(
    r"^(?:index|preface|foreword|colophon|cover|appendix|toc|table\s+of\s+contents)\b",
    re.IGNORECASE,
)
_OREILLY_FILENAME_RE = re.compile(
    r"^(?P<num>\d+)\.\s+(?P<title>.+?)\s+_\s+(?P<book>.+)\.pdf$",
    re.IGNORECASE,
)
_GENERIC_FILENAME_RE = re.compile(
    r"^(?:ch(?:apter)?[\s._-]*)?(?P<num>\d+)[\s._-]+(?P<title>.+)\.pdf$",
    re.IGNORECASE,
)
_META_TITLE_SPLIT_RE = re.compile(
    r"^(?:(?P<num>\d+)\.\s*)?(?P<title>.+?)\s*\|\s*(?P<book>.+)$"
)
_META_TITLE_NUM_RE = re.compile(r"^(?P<num>\d+)\.\s*(?P<title>.+)$")


def parse_chapter_selection(spec: str | None) -> set[int] | None:
    """Parse a chapter selection string like '1-4,6' into a set of 1-based chapter numbers."""
    if spec is None or not spec.strip():
        return None

    selected: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Empty token in chapter selection {spec!r}")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                raise ValueError(f"Invalid chapter range {part!r} in {spec!r}")
            start = int(bounds[0].strip())
            end = int(bounds[1].strip())
            if start < 1 or end < start:
                raise ValueError(f"Invalid chapter range {part!r} in {spec!r}")
            selected.update(range(start, end + 1))
        else:
            num = int(part)
            if num < 1:
                raise ValueError(f"Chapter numbers must be >= 1, got {num}")
            selected.add(num)
    return selected


def _slugify(text: str) -> str:
    """Convert arbitrary text into a lowercase ASCII kebab-case slug."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return slug


def _alnum_key(text: str) -> str:
    """Return lowercase alphanumeric characters for fuzzy title matching."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "", ascii_text.lower())


def _clean_generic_title(raw_title: str) -> str:
    """Normalize underscores or hyphens into spaces when filename lacks spaces."""
    title = raw_title.strip()
    if " " not in title:
        if "_" in title:
            title = title.replace("_", " ")
        elif "-" in title:
            title = title.replace("-", " ")
    return re.sub(r"\s+", " ", title).strip()


def _inspect_pdf_metadata(
    pdf_path: Path,
    parsed_title: str,
    parsed_book: str | None,
) -> tuple[int, str, str | None]:
    """Read PDF page count and recover title/book punctuation from /Title metadata."""
    with pymupdf.open(pdf_path) as doc:
        page_count = len(doc)
        meta_title = ((doc.metadata or {}).get("title") or "").strip()

    title = parsed_title
    book = parsed_book
    if not meta_title:
        return page_count, title, book

    split_match = _META_TITLE_SPLIT_RE.match(meta_title)
    if split_match:
        cand_title = split_match.group("title").strip()
        cand_book = split_match.group("book").strip()
        if _alnum_key(cand_title) == _alnum_key(parsed_title):
            title = cand_title
        if parsed_book is None or _alnum_key(cand_book) == _alnum_key(parsed_book):
            book = cand_book
        return page_count, title, book

    num_match = _META_TITLE_NUM_RE.match(meta_title)
    cand_title = num_match.group("title").strip() if num_match else meta_title
    if _alnum_key(cand_title) == _alnum_key(parsed_title):
        title = cand_title
    return page_count, title, book


def _parse_filename(filename: str) -> tuple[int, str, str | None] | None:
    """Extract (number, title, optional_book_title) from a chapter PDF filename."""
    oreilly_match = _OREILLY_FILENAME_RE.match(filename)
    if oreilly_match:
        return (
            int(oreilly_match.group("num")),
            oreilly_match.group("title").strip(),
            oreilly_match.group("book").strip(),
        )

    generic_match = _GENERIC_FILENAME_RE.match(filename)
    if generic_match:
        return (
            int(generic_match.group("num")),
            _clean_generic_title(generic_match.group("title")),
            None,
        )

    return None


def _build_chapter_from_override(
    entry: str | dict[str, Any],
    default_number: int,
    pdf_dir: Path,
) -> tuple[DiscoveredChapter, str | None]:
    """Build a DiscoveredChapter from a book-source.toml chapters entry."""
    if isinstance(entry, str):
        source_file = entry
        override_num: int | None = None
        override_title: str | None = None
        override_slug: str | None = None
    else:
        source_file = str(entry.get("source_file") or entry.get("file") or "").strip()
        if not source_file:
            raise ValueError(f"Invalid chapter override entry without 'file'/'source_file': {entry}")
        override_num = int(entry["number"]) if "number" in entry else None
        override_title = str(entry["title"]).strip() if "title" in entry else None
        override_slug = str(entry["slug"]).strip() if "slug" in entry else None

    pdf_path = pdf_dir / source_file
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Chapter PDF declared in book-source.toml not found: {pdf_path}")

    parsed = _parse_filename(source_file)
    base_num = override_num if override_num is not None else (parsed[0] if parsed else default_number)
    base_title = (
        override_title
        if override_title is not None
        else (parsed[1] if parsed else _clean_generic_title(pdf_path.stem))
    )
    parsed_book = parsed[2] if parsed else None
    page_count, recovered_title, recovered_book = _inspect_pdf_metadata(
        pdf_path, base_title, parsed_book
    )
    final_title = override_title if override_title is not None else recovered_title
    title_slug = _slugify(final_title)
    final_slug = override_slug or (f"ch{base_num:02d}-{title_slug}" if title_slug else f"ch{base_num:02d}")
    return (
        DiscoveredChapter(
            number=base_num,
            title=final_title,
            slug=final_slug,
            source_file=source_file,
            page_count=page_count,
        ),
        recovered_book,
    )


def scan_pdf_dir(pdf_dir: Path) -> BookManifest:
    """Scan a directory of textbook PDFs and return a numerically ordered BookManifest."""
    root = Path(pdf_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"PDF directory does not exist: {root}")

    source_cfg: dict[str, Any] = {}
    override_path = root / "book-source.toml"
    if override_path.is_file():
        source_cfg = tomllib.loads(override_path.read_text(encoding="utf-8"))

    chapter_glob = str(source_cfg.get("chapter_glob", "*.pdf"))
    extra_skip_patterns = [
        re.compile(str(pat), re.IGNORECASE) for pat in source_cfg.get("skip_patterns", [])
    ]

    all_pdfs = sorted((p for p in root.glob(chapter_glob) if p.is_file()), key=lambda p: p.name)
    chapters: list[DiscoveredChapter] = []
    skipped_files: list[str] = []
    inferred_book_titles: list[str] = []

    if "chapters" in source_cfg:
        declared = source_cfg["chapters"]
        declared_files: set[str] = set()
        for idx, entry in enumerate(declared, start=1):
            chapter, book_title = _build_chapter_from_override(entry, idx, root)
            chapters.append(chapter)
            declared_files.add(chapter.source_file)
            if book_title:
                inferred_book_titles.append(book_title)
        for pdf_path in all_pdfs:
            if pdf_path.name not in declared_files:
                skipped_files.append(pdf_path.name)
    else:
        for pdf_path in all_pdfs:
            if _DEFAULT_SKIP_RE.search(pdf_path.stem) or any(
                pat.search(pdf_path.name) or pat.search(pdf_path.stem) for pat in extra_skip_patterns
            ):
                skipped_files.append(pdf_path.name)
                oreilly_skip = re.match(r"^.+?\s+_\s+(?P<book>.+)\.pdf$", pdf_path.name)
                if oreilly_skip:
                    inferred_book_titles.append(oreilly_skip.group("book").strip())
                continue

            parsed = _parse_filename(pdf_path.name)
            if parsed is None:
                skipped_files.append(pdf_path.name)
                continue

            number, raw_title, parsed_book = parsed
            page_count, title, book_title = _inspect_pdf_metadata(
                pdf_path, raw_title, parsed_book
            )
            if book_title:
                inferred_book_titles.append(book_title)
            title_slug = _slugify(title)
            slug = f"ch{number:02d}-{title_slug}" if title_slug else f"ch{number:02d}"
            chapters.append(
                DiscoveredChapter(
                    number=number,
                    title=title,
                    slug=slug,
                    source_file=pdf_path.name,
                    page_count=page_count,
                )
            )
        chapters.sort(key=lambda ch: (ch.number, ch.source_file))

    book_title = str(source_cfg.get("title") or "").strip()
    if not book_title:
        book_title = inferred_book_titles[0] if inferred_book_titles else root.resolve().name

    book_id = str(source_cfg.get("id") or "").strip()
    if not book_id:
        book_id = _slugify(book_title) or "book"

    return BookManifest(
        id=book_id,
        title=book_title,
        source_dir=str(pdf_dir),
        chapters=chapters,
        skipped_files=sorted(skipped_files),
    )
