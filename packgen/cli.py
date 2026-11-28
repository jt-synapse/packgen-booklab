"""Unified Typer + Rich CLI for scanning, extracting, generating, and validating packs."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Annotated, NoReturn, cast

import typer
from rich.console import Console
from rich.table import Table

from packgen.discovery import parse_chapter_selection, scan_pdf_dir
from packgen.extractor import extract_chapter, write_ir
from packgen.generator import GenerateConfig, generate_book_pack
from packgen.profiles.base import load_profile
from packgen.providers import ProviderError, create_provider
from packgen.schemas import BookManifest, DiscoveredChapter
from packgen.validator import validate_pack

app = typer.Typer(
    no_args_is_help=True,
    help="Textbook PDF-to-Curriculum-Pack generator and offline validator.",
)


def _console() -> Console:
    """Create a Rich Console bound to the active stdout stream."""
    return Console()


def _fail(console: Console, message: str) -> NoReturn:
    """Print a clean error message and exit with status code 1."""
    console.print(f"[bold red]Error:[/bold red] {message}")
    raise typer.Exit(code=1)


def _parse_chapters_or_exit(console: Console, chapters: str | None) -> set[int] | None:
    """Parse --chapters filter string or exit 1 on invalid syntax."""
    try:
        return parse_chapter_selection(chapters)
    except ValueError as exc:
        _fail(console, str(exc))


def _validate_timeout_or_exit(console: Console, timeout: float) -> None:
    """Reject non-positive or non-finite --timeout values with exit code 1."""
    if not math.isfinite(timeout) or timeout <= 0:
        _fail(console, f"--timeout must be greater than 0 (got {timeout!r}).")


def _scan_or_exit(console: Console, pdf_dir: Path) -> BookManifest:
    """Scan pdf_dir into a BookManifest or exit 1 on error."""
    try:
        return scan_pdf_dir(pdf_dir)
    except (FileNotFoundError, ValueError) as exc:
        _fail(console, str(exc))


def _filter_chapters(
    console: Console,
    manifest: BookManifest,
    selected: set[int] | None,
) -> list[DiscoveredChapter]:
    """Return matching chapters from manifest or exit 1 when none are available."""
    if not manifest.chapters:
        _fail(console, f"No chapters discovered in {manifest.source_dir}")
    if selected is None:
        return list(manifest.chapters)
    matched = [ch for ch in manifest.chapters if ch.number in selected]
    if not matched:
        _fail(console, f"No chapters matched selection {sorted(selected)}")
    return matched


@app.command()
def scan(
    pdf_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing textbook chapter PDFs."),
    ],
) -> None:
    """Scan a textbook PDF directory and display discovered chapters and metadata."""
    console = _console()
    manifest = _scan_or_exit(console, pdf_dir)

    console.print(f"[bold]Book:[/bold] {manifest.title} ([cyan]{manifest.id}[/cyan])")
    console.print(f"[bold]Source:[/bold] {manifest.source_dir}")

    table = Table(title=f"Discovered Chapters ({len(manifest.chapters)})")
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Filename")
    table.add_column("Pages", justify="right")

    for ch in manifest.chapters:
        table.add_row(str(ch.number), ch.title, ch.source_file, str(ch.page_count))
    console.print(table)

    if manifest.skipped_files:
        console.print(
            f"[yellow]Skipped files ({len(manifest.skipped_files)}):[/yellow] "
            + ", ".join(manifest.skipped_files)
        )


@app.command()
def extract(
    pdf_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing textbook chapter PDFs."),
    ],
    chapters: Annotated[
        str | None,
        typer.Option("--chapters", help="Chapter selection, e.g. '1-4,6'."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output work directory (defaults to .work/<book_id>)."),
    ] = None,
) -> None:
    """Extract selected chapter PDFs into ChapterIR JSON and section-marked Markdown."""
    console = _console()
    selected = _parse_chapters_or_exit(console, chapters)
    manifest = _scan_or_exit(console, pdf_dir)
    target_chapters = _filter_chapters(console, manifest, selected)

    work_dir = out if out is not None else Path(".work") / manifest.id
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )

    table = Table(title=f"Extracted Chapters -> {work_dir}")
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Sections", justify="right")
    table.add_column("JSON")
    table.add_column("Markdown")

    for ch in target_chapters:
        try:
            ir = extract_chapter(ch, pdf_dir)
        except FileNotFoundError as exc:
            _fail(console, str(exc))
        json_path, md_path = write_ir(ir, work_dir)
        table.add_row(
            str(ch.number),
            ch.title,
            str(len(ir.sections)),
            str(json_path),
            str(md_path),
        )

    console.print(table)


@app.command()
def generate(
    pdf_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing textbook chapter PDFs."),
    ],
    chapters: Annotated[
        str | None,
        typer.Option("--chapters", help="Chapter selection, e.g. '1-4,6'."),
    ] = None,
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            help="Built-in profile slug or path to a custom TOML profile.",
        ),
    ] = "fluent-python",
    provider: Annotated[
        str,
        typer.Option("--provider", help="LLM provider ('gemini' or 'openai')."),
    ] = "gemini",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model identifier override."),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Custom OpenAI-compatible endpoint base URL."),
    ] = None,
    api_key_env: Annotated[
        str | None,
        typer.Option("--api-key-env", help="Environment variable holding the provider API key."),
    ] = None,
    blueprint_only: Annotated[
        bool,
        typer.Option("--blueprint-only", help="Run Pass 1 blueprint synthesis only."),
    ] = False,
    resume: Annotated[
        bool,
        typer.Option("--resume", help="Reuse cached IR, blueprints, and passing drills."),
    ] = False,
    max_retries: Annotated[
        int,
        typer.Option("--max-retries", min=0, help="Maximum repair retries per snippet or drill."),
    ] = 3,
    allow_unverified_optional: Annotated[
        bool,
        typer.Option(
            "--allow-unverified-optional",
            help="Retain drills/snippets whose optional packages are unavailable locally.",
        ),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Output curriculum pack directory (defaults to curriculum/<book_id>).",
        ),
    ] = None,
    work_dir: Annotated[
        Path | None,
        typer.Option(
            "--work-dir",
            help="Intermediate work directory (defaults to .work/<book_id>).",
        ),
    ] = None,
    python_bin: Annotated[
        str,
        typer.Option("--python", help="Python interpreter binary for verification."),
    ] = sys.executable,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Per-execution verification timeout in seconds."),
    ] = 5.0,
) -> None:
    """Generate a verified curriculum pack from textbook chapter PDFs."""
    console = _console()
    _validate_timeout_or_exit(console, timeout)
    selected = _parse_chapters_or_exit(console, chapters)
    manifest = _scan_or_exit(console, pdf_dir)

    out_dir = out if out is not None else Path("curriculum") / manifest.id
    resolved_work_dir = work_dir if work_dir is not None else Path(".work") / manifest.id

    try:
        book_profile = load_profile(profile)
        llm_provider = create_provider(
            provider=cast(str, provider),  # type: ignore[arg-type]
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
        )
        config = GenerateConfig(
            chapters=selected,
            profile=book_profile,
            out_dir=out_dir,
            work_dir=resolved_work_dir,
            runtime_bin=python_bin,
            timeout_s=timeout,
            blueprint_only=blueprint_only,
            resume=resume,
            max_retries=max_retries,
            allow_unverified_optional=allow_unverified_optional,
        )
        results = generate_book_pack(pdf_dir=pdf_dir, provider=llm_provider, config=config)
    except (FileNotFoundError, ValueError, ProviderError) as exc:
        _fail(console, str(exc))

    table = Table(title=f"Generated Pack -> {out_dir}")
    table.add_column("Chapter", style="cyan")
    table.add_column("Verified", justify="right", style="green")
    table.add_column("Repaired", justify="right", style="yellow")
    table.add_column("Quarantined", justify="right", style="red")
    table.add_column("Blueprint")

    for res in results:
        table.add_row(
            res.chapter_dir_name,
            str(len(res.verified_drills)),
            str(res.repaired_count),
            str(len(res.quarantined_drills)),
            str(res.blueprint_path),
        )
    console.print(table)

    usage = llm_provider.usage
    console.print(
        f"[bold]Token Usage:[/bold] calls={usage.calls}, "
        f"input_tokens={usage.input_tokens}, output_tokens={usage.output_tokens}"
    )


@app.command()
def validate(
    pack_dir: Annotated[
        Path,
        typer.Argument(help="Curriculum pack directory containing book.toml."),
    ],
    chapters: Annotated[
        str | None,
        typer.Option("--chapters", help="Chapter selection, e.g. '1-4,6'."),
    ] = None,
    python_bin: Annotated[
        str,
        typer.Option("--python", help="Python interpreter binary for verification."),
    ] = sys.executable,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Per-execution verification timeout in seconds."),
    ] = 5.0,
    strict_optional: Annotated[
        bool,
        typer.Option(
            "--strict-optional",
            help="Fail if any drill or snippet requires an unavailable optional package.",
        ),
    ] = False,
) -> None:
    """Validate an existing curriculum pack offline without making LLM calls."""
    console = _console()
    _validate_timeout_or_exit(console, timeout)
    selected = _parse_chapters_or_exit(console, chapters)
    report = validate_pack(
        pack_dir=pack_dir,
        chapters=selected,
        python_bin=python_bin,
        timeout_s=timeout,
        strict_optional=strict_optional,
    )

    table = Table(title=f"Validation Report: {report.pack_dir}")
    table.add_column("Chapter", style="cyan")
    table.add_column("Status")
    table.add_column("Snippets (Pass/Fail/Skip)", justify="right")
    table.add_column("Drills (Pass/Fail/Skip)", justify="right")

    for ch in report.chapters:
        snip_pass = sum(1 for s in ch.snippets if s.status == "passed")
        snip_fail = sum(1 for s in ch.snippets if s.status == "failed")
        snip_skip = sum(1 for s in ch.snippets if s.status == "skipped_optional")
        drill_pass = sum(1 for d in ch.drills if d.status == "passed")
        drill_fail = sum(1 for d in ch.drills if d.status == "failed")
        drill_skip = sum(1 for d in ch.drills if d.status == "skipped_optional")
        status_cell = "[green]PASS[/green]" if ch.passed else "[red]FAIL[/red]"
        table.add_row(
            ch.chapter_dir,
            status_cell,
            f"{snip_pass}/{snip_fail}/{snip_skip}",
            f"{drill_pass}/{drill_fail}/{drill_skip}",
        )
    console.print(table)

    overall = "[bold green]PASS[/bold green]" if report.passed else "[bold red]FAIL[/bold red]"
    console.print(
        f"[bold]Overall:[/bold] {overall} | skipped_optional={report.skipped_optional_count}"
    )

    if not strict_optional and report.skipped_optional_count > 0:
        console.print(
            f"[yellow]Warning:[/yellow] Skipped {report.skipped_optional_count} optional "
            "item(s) due to missing optional packages:"
        )
        for ch in report.chapters:
            for snip in ch.snippets:
                if snip.status == "skipped_optional":
                    pkgs = ", ".join(snip.missing_optional_packages)
                    console.print(f"  - snippet {ch.chapter_dir}/lesson.md#{snip.id}: {pkgs}")
            for drill in ch.drills:
                if drill.status == "skipped_optional":
                    pkgs = ", ".join(drill.missing_optional_packages)
                    drill_label = drill.id or drill.filename
                    console.print(f"  - drill {drill_label} ({drill.filename}): {pkgs}")

    if report.errors:
        console.print("[bold red]Errors:[/bold red]")
        for err in report.errors:
            console.print(f"  - {err}")

    raise typer.Exit(code=0 if report.passed else 1)
