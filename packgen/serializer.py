"""Canonical TOML pack serializer and lesson.md runnable fence parser."""

import re
from pathlib import Path

import tomli_w

from packgen.schemas import BookMeta, ChapterMeta, DrillSpec, RunnableSnippet

_RUNNABLE_FENCE_RE = re.compile(
    r"^(?P<open>```python[ \t]+runnable\b(?P<attrs>[^\r\n]*)\r?\n)"
    r"(?P<code>.*?)"
    r"(?P<close>^```[ \t]*\r?$)",
    re.MULTILINE | re.DOTALL,
)
_RUNNABLE_HEADER_RE = re.compile(
    r"^(?P<open>```python[ \t]+runnable\b(?P<attrs>[^\r\n]*)(?P<nl>\r?\n|$))",
    re.MULTILINE,
)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')


def _parse_fence_attrs(raw_attrs: str) -> dict[str, str]:
    """Parse key="value" attributes from a runnable python fence header."""
    attrs: dict[str, str] = {}
    for match in _ATTR_RE.finditer(raw_attrs):
        key = match.group(1)
        val = match.group(2) if match.group(2) is not None else match.group(3)
        attrs[key] = val
    return attrs


def parse_runnable_snippets(lesson_md: str) -> list[RunnableSnippet]:
    """Extract all ```python runnable ...``` fenced code snippets from lesson Markdown."""
    snippets: list[RunnableSnippet] = []
    for match in _RUNNABLE_FENCE_RE.finditer(lesson_md):
        attrs = _parse_fence_attrs(match.group("attrs"))
        snippet_id = attrs.get("id", "").strip()
        if not snippet_id:
            raise ValueError(
                f"Runnable python fence is missing a non-empty id attribute: {match.group('attrs')!r}"
            )

        requires = [pkg.strip() for pkg in attrs.get("requires", "").split(",") if pkg.strip()]
        expect_error = attrs.get("expect_error", "").strip() or None
        code = match.group("code").replace("\r\n", "\n").removesuffix("\n")

        snippets.append(
            RunnableSnippet(
                id=snippet_id,
                code=code,
                requires=requires,
                expect_error=expect_error,
            )
        )
    return snippets


def replace_runnable_snippet(lesson_md: str, snippet_id: str, new_code: str) -> str:
    """Replace the code body of a specific ```python runnable id="..."``` block."""
    found = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal found
        attrs = _parse_fence_attrs(match.group("attrs"))
        if attrs.get("id", "").strip() != snippet_id:
            return match.group(0)
        found = True
        open_line = match.group("open")
        newline = "\r\n" if open_line.endswith("\r\n") else "\n"
        body = new_code.replace("\r\n", "\n").rstrip("\n")
        if body:
            body = body.replace("\n", newline) + newline
        return f"{open_line}{body}{match.group('close')}"

    updated = _RUNNABLE_FENCE_RE.sub(_replace, lesson_md)
    if not found:
        raise ValueError(f"Runnable snippet id {snippet_id!r} not found in lesson markdown")
    return updated


def downgrade_runnable_snippet(lesson_md: str, snippet_id: str) -> str:
    """Downgrade a ```python runnable id="..."``` header to a plain ```python fence."""
    found = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal found
        attrs = _parse_fence_attrs(match.group("attrs"))
        if attrs.get("id", "").strip() != snippet_id:
            return match.group(0)
        found = True
        newline = "\r\n" if match.group("open").endswith("\r\n") else "\n"
        return f"```python{newline}{match.group('code')}{match.group('close')}"

    updated = _RUNNABLE_FENCE_RE.sub(_replace, lesson_md)
    if not found:
        raise ValueError(f"Runnable snippet id {snippet_id!r} not found in lesson markdown")
    return updated


def downgrade_malformed_runnable_fences(lesson_md: str) -> str:
    """Downgrade any ```python runnable fence missing a non-empty id to ```python."""

    def _replace(match: re.Match[str]) -> str:
        attrs = _parse_fence_attrs(match.group("attrs"))
        if attrs.get("id", "").strip():
            return match.group(0)
        return f"```python{match.group('nl')}"

    return _RUNNABLE_HEADER_RE.sub(_replace, lesson_md)


def write_book_toml(book: BookMeta, pack_dir: Path) -> Path:
    """Serialize a BookMeta model to <pack_dir>/book.toml."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    out_path = pack_dir / "book.toml"
    out_path.write_text(
        tomli_w.dumps(book.model_dump(exclude_none=True), multiline_strings=True),
        encoding="utf-8",
    )
    return out_path


def write_drill_toml(drill: DrillSpec, path: Path) -> Path:
    """Serialize a DrillSpec model to a drill TOML file, omitting None tables."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        tomli_w.dumps(drill.model_dump(exclude_none=True), multiline_strings=True),
        encoding="utf-8",
    )
    return path


def _chapter_dir_name(chapter: ChapterMeta) -> str:
    """Compute canonical chapter directory name without duplicating an existing id prefix."""
    if not chapter.slug:
        return chapter.id
    if chapter.slug == chapter.id or chapter.slug.startswith(f"{chapter.id}-"):
        return chapter.slug
    return f"{chapter.id}-{chapter.slug}"


def write_chapter_pack(
    chapter: ChapterMeta,
    lesson_md: str,
    drills: list[tuple[str, DrillSpec]],
    pack_dir: Path,
) -> Path:
    """Write a chapter's chapter.toml, lesson.md, and drills/*.toml under <pack_dir>/chapters/."""
    if not chapter.drills and drills:
        chapter = chapter.model_copy(update={"drills": [fname for fname, _ in drills]})

    chapter_dir = pack_dir / "chapters" / _chapter_dir_name(chapter)
    drills_dir = chapter_dir / "drills"
    drills_dir.mkdir(parents=True, exist_ok=True)

    chapter_data = chapter.model_dump(exclude_none=True)
    if "concepts" in chapter_data:
        concepts = chapter_data.pop("concepts")
        chapter_data["concepts"] = concepts

    (chapter_dir / "chapter.toml").write_text(
        tomli_w.dumps(chapter_data, multiline_strings=True),
        encoding="utf-8",
    )
    (chapter_dir / "lesson.md").write_text(lesson_md, encoding="utf-8")

    expected_fnames = {fname for fname, _ in drills}
    for stale_path in drills_dir.glob("*.toml"):
        if stale_path.name not in expected_fnames:
            stale_path.unlink()

    for fname, drill in drills:
        write_drill_toml(drill, drills_dir / fname)

    return chapter_dir
