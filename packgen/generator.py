"""Two-pass pedagogical curriculum pack generator with bounded repair and quarantine."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from packgen.discovery import scan_pdf_dir
from packgen.extractor import extract_chapter, render_ir_markdown, write_ir
from packgen.profiles.base import BookProfile, Verifier
from packgen.prompts import (
    RepairedSnippet,
    build_drill_repair_prompts,
    build_pass1_prompts,
    build_pass2_drill_prompts,
    build_pass2_schema_repair_prompts,
    build_snippet_repair_prompts,
    format_harness_diagnostics,
)
from packgen.providers.base import LLMProvider, StructuredOutputError
from packgen.schemas import (
    BookManifest,
    BookMeta,
    ChapterBlueprint,
    ChapterIR,
    ChapterMeta,
    DiscoveredChapter,
    DrillPlanItem,
    DrillSpec,
    HarnessResult,
)
from packgen.serializer import (
    downgrade_malformed_runnable_fences,
    downgrade_runnable_snippet,
    parse_runnable_snippets,
    replace_runnable_snippet,
    write_book_toml,
    write_chapter_pack,
    write_drill_toml,
)
from packgen.validator import PythonVerifier


class GenerateConfig(BaseModel):
    """Configuration controlling two-pass generation, caching, repair, and quarantine."""

    chapters: set[int] | None = None
    profile: BookProfile
    out_dir: Path
    work_dir: Path
    runtime_bin: str = sys.executable
    timeout_s: float = Field(default=5.0, gt=0)
    blueprint_only: bool = False
    resume: bool = False
    max_retries: int = Field(default=3, ge=0)
    allow_unverified_optional: bool = False


class ChapterBuildResult(BaseModel):
    """Summary of generated, repaired, and quarantined artifacts for one chapter."""

    chapter_id: str
    chapter_dir_name: str
    verified_drills: list[str] = Field(default_factory=list)
    quarantined_drills: list[str] = Field(default_factory=list)
    repaired_count: int = 0
    blueprint_path: Path


@dataclass
class _GateOutcome:
    passed: bool
    quarantine_immediately: bool = False
    failure_reason: str = ""
    harness_result: HarnessResult | None = None
    missing_optional_packages: list[str] = field(default_factory=list)


def _resolve_verifier(config: GenerateConfig, verifier: Verifier | None) -> Verifier:
    if verifier is not None:
        return verifier
    if config.profile.verifier == "python":
        return PythonVerifier()
    raise ValueError(f"Unsupported profile verifier {config.profile.verifier!r}")


def _detect_python_version(runtime_bin: str) -> str:
    """Detect the Python version string of runtime_bin without failing generation."""
    if runtime_bin == sys.executable:
        return sys.version.split()[0]
    try:
        proc = subprocess.run(
            [runtime_bin, "-c", "import sys; print(sys.version.split()[0])"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return sys.version.split()[0]
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return sys.version.split()[0]


def _chapter_id_for(chapter: DiscoveredChapter) -> str:
    return f"ch{chapter.number:02d}"


def _chapter_dir_name_for(chapter: DiscoveredChapter) -> str:
    chapter_id = _chapter_id_for(chapter)
    if not chapter.slug:
        return chapter_id
    if chapter.slug == chapter_id or chapter.slug.startswith(f"{chapter_id}-"):
        return chapter.slug
    return f"{chapter_id}-{chapter.slug}"


def _safe_drill_slug(slug: str) -> str:
    cleaned = slug.strip().removesuffix(".toml")
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", cleaned).strip("-")
    return cleaned or "drill"


def _strip_markdown_code_fences(code: str) -> str:
    """Strip accidental outer markdown triple-backtick fences from generated code."""
    stripped = code.strip()
    if not stripped.startswith("```"):
        return code
    lines = stripped.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1])
    return code


def _normalize_generated_drill(
    drill: DrillSpec,
    drill_id: str,
    plan_item: DrillPlanItem,
) -> DrillSpec:
    """Enforce canonical drill_id and propagate planned optional_packages onto DrillMeta."""
    meta_updates: dict[str, Any] = {}
    if drill.meta.id != drill_id:
        meta_updates["id"] = drill_id

    if plan_item.optional_packages:
        merged_pkgs = list(
            dict.fromkeys(
                pkg.strip()
                for pkg in [*drill.meta.optional_packages, *plan_item.optional_packages]
                if pkg.strip()
            )
        )
        if merged_pkgs != drill.meta.optional_packages:
            meta_updates["optional_packages"] = merged_pkgs

    if not meta_updates:
        return drill
    return drill.model_copy(update={"meta": drill.meta.model_copy(update=meta_updates)})


def _has_non_empty_panel(inspect_panels: dict[str, Any] | None) -> bool:
    if not inspect_panels:
        return False
    return any(
        value is not None
        and (not isinstance(value, (dict, list, str, tuple, set)) or len(value) > 0)
        for value in inspect_panels.values()
    )


def _load_or_extract_ir(
    chapter: DiscoveredChapter,
    pdf_dir: Path,
    work_dir: Path,
) -> tuple[ChapterIR, str]:
    ir_json_path = work_dir / "ir" / f"{chapter.slug}.json"
    ir_md_path = work_dir / "ir" / f"{chapter.slug}.md"
    if ir_json_path.is_file():
        ir = ChapterIR.model_validate_json(ir_json_path.read_text(encoding="utf-8"))
        ir_md = (
            ir_md_path.read_text(encoding="utf-8")
            if ir_md_path.is_file()
            else render_ir_markdown(ir)
        )
        return ir, ir_md

    ir = extract_chapter(chapter, pdf_dir)
    write_ir(ir, work_dir)
    return ir, render_ir_markdown(ir)


def _slice_ir_sections(ir: ChapterIR, ir_md: str, section_ids: list[str]) -> str:
    if not section_ids:
        return ir_md
    wanted = {sid.strip().upper() for sid in section_ids if sid.strip()}
    if not wanted:
        return ir_md
    matched = [sec for sec in ir.sections if sec.id.upper() in wanted]
    if not matched:
        return ir_md
    return render_ir_markdown(ChapterIR(chapter=ir.chapter, sections=matched))


def _verify_and_repair_lesson_snippets(
    lesson_md: str,
    provider: LLMProvider,
    verifier: Verifier,
    config: GenerateConfig,
) -> tuple[str, int]:
    """Verify every runnable fence in lesson_md; repair or downgrade unrunnable ones."""
    lesson_md = downgrade_malformed_runnable_fences(lesson_md)
    snippets = parse_runnable_snippets(lesson_md)
    repaired_count = 0

    for snippet in snippets:
        current_snippet = snippet
        res = verifier.verify_snippet(
            code=current_snippet.code,
            requires=current_snippet.requires,
            expect_error=current_snippet.expect_error,
            runtime_bin=config.runtime_bin,
            timeout_s=config.timeout_s,
        )
        if res.missing_optional_packages:
            if not config.allow_unverified_optional:
                lesson_md = downgrade_runnable_snippet(lesson_md, snippet.id)
            continue
        if res.passed:
            continue

        repaired_ok = False
        for _ in range(config.max_retries):
            rep_sys, rep_usr = build_snippet_repair_prompts(current_snippet, res)
            try:
                repaired = provider.generate_structured(rep_sys, rep_usr, RepairedSnippet)
            except StructuredOutputError as exc:
                res = HarnessResult(
                    mode="snippet",
                    passed=False,
                    python_version=res.python_version,
                    duration_ms=0.0,
                    error=f"Structured output validation failed for RepairedSnippet: {exc}",
                )
                continue
            candidate_code = _strip_markdown_code_fences(repaired.code)
            res = verifier.verify_snippet(
                code=candidate_code,
                requires=current_snippet.requires,
                expect_error=current_snippet.expect_error,
                runtime_bin=config.runtime_bin,
                timeout_s=config.timeout_s,
            )
            current_snippet = current_snippet.model_copy(update={"code": candidate_code})
            if res.missing_optional_packages:
                if not config.allow_unverified_optional:
                    lesson_md = downgrade_runnable_snippet(lesson_md, snippet.id)
                break
            if res.passed:
                lesson_md = replace_runnable_snippet(lesson_md, snippet.id, candidate_code)
                repaired_count += 1
                repaired_ok = True
                break

        if not repaired_ok and not res.missing_optional_packages:
            lesson_md = downgrade_runnable_snippet(lesson_md, snippet.id)

    return lesson_md, repaired_count


def _check_optional_packages_gate(
    res: HarnessResult,
    config: GenerateConfig,
) -> _GateOutcome | None:
    """Apply the optional-package policy to a harness result if packages are missing."""
    if not res.missing_optional_packages:
        return None
    if config.allow_unverified_optional:
        return _GateOutcome(
            passed=True,
            missing_optional_packages=res.missing_optional_packages,
        )
    return _GateOutcome(
        passed=False,
        quarantine_immediately=True,
        failure_reason=(
            f"Missing optional packages: {', '.join(res.missing_optional_packages)}"
        ),
        harness_result=res,
        missing_optional_packages=res.missing_optional_packages,
    )


def _verify_drill_candidate(
    drill: DrillSpec,
    verifier: Verifier,
    config: GenerateConfig,
    expected_archetype: Literal["implement", "refactor", "predict"] | None = None,
) -> _GateOutcome:
    """Run all deterministic verification gates for a candidate DrillSpec."""
    archetype = drill.meta.archetype
    if expected_archetype is not None and archetype != expected_archetype:
        return _GateOutcome(
            passed=False,
            failure_reason=(
                f"meta.archetype mismatch: expected {expected_archetype!r} from drill plan, "
                f"got {archetype!r}; regenerate with meta.archetype={expected_archetype!r}"
            ),
        )

    primary_mode: Literal["predict", "solution"] = (
        "predict" if archetype == "predict" else "solution"
    )
    primary_res = verifier.verify_drill(
        drill,
        primary_mode,
        runtime_bin=config.runtime_bin,
        timeout_s=config.timeout_s,
    )
    if opt_gate := _check_optional_packages_gate(primary_res, config):
        return opt_gate

    if not primary_res.passed:
        label = (
            "predict drill failed validation"
            if primary_mode == "predict"
            else "solution_code failed verification"
        )
        return _GateOutcome(
            passed=False,
            failure_reason=f"{label}:\n{format_harness_diagnostics(primary_res)}",
            harness_result=primary_res,
        )

    if archetype in ("implement", "refactor") and (
        primary_res.test_results is None or primary_res.test_results.total <= 0
    ):
        return _GateOutcome(
            passed=False,
            failure_reason=(
                "solution_code executed 0 tests; code.test_code must contain "
                "at least one doctest, assert, or test_* function"
            ),
            harness_result=primary_res,
        )

    if drill.inspect is not None and not _has_non_empty_panel(primary_res.inspect_panels):
        return _GateOutcome(
            passed=False,
            failure_reason="[inspect].script produced no non-empty inspect_panels",
            harness_result=primary_res,
        )

    if archetype in ("implement", "refactor"):
        starter_res = verifier.verify_drill(
            drill,
            "starter",
            runtime_bin=config.runtime_bin,
            timeout_s=config.timeout_s,
        )
        if opt_gate := _check_optional_packages_gate(starter_res, config):
            return opt_gate
        if starter_res.passed:
            return _GateOutcome(
                passed=False,
                failure_reason=(
                    "starter_code unexpectedly passed verification (pre-solved starter); "
                    "starter_code must fail tests or ast_rules"
                ),
                harness_result=starter_res,
            )

    return _GateOutcome(passed=True)


def _try_load_verified_existing_drill(
    drill_path: Path,
    verifier: Verifier,
    config: GenerateConfig,
    expected_archetype: Literal["implement", "refactor", "predict"] | None = None,
) -> DrillSpec | None:
    """Load an existing drill TOML and return it only if it passes all gates."""
    if not drill_path.is_file():
        return None
    try:
        raw = tomllib.loads(drill_path.read_text(encoding="utf-8"))
        drill = DrillSpec.model_validate(raw)
    except (OSError, tomllib.TOMLDecodeError, ValueError):
        return None

    gate = _verify_drill_candidate(
        drill, verifier, config, expected_archetype=expected_archetype
    )
    return drill if gate.passed else None


def _quarantine_drill(
    work_dir: Path,
    chapter_id: str,
    chapter_dir_name: str,
    fname: str,
    drill_id: str,
    drill: DrillSpec | None,
    gate: _GateOutcome,
    attempts_history: list[dict[str, Any]],
) -> None:
    failed_dir = work_dir / "failed" / chapter_dir_name
    failed_dir.mkdir(parents=True, exist_ok=True)
    toml_path = failed_dir / fname
    if drill is not None:
        write_drill_toml(drill, toml_path)
    elif toml_path.is_file():
        toml_path.unlink()

    diag_payload = {
        "drill_id": drill.meta.id if drill is not None else drill_id,
        "filename": fname,
        "chapter_id": chapter_id,
        "chapter_dir_name": chapter_dir_name,
        "failure_reason": gate.failure_reason,
        "missing_optional_packages": gate.missing_optional_packages,
        "quarantine_immediately": gate.quarantine_immediately,
        "attempts": attempts_history,
    }
    (failed_dir / f"{fname}.diagnostics.json").write_text(
        json.dumps(diag_payload, indent=2),
        encoding="utf-8",
    )


def _clear_stale_quarantine(work_dir: Path, chapter_dir_name: str, fname: str) -> None:
    failed_dir = work_dir / "failed" / chapter_dir_name
    for target in (failed_dir / fname, failed_dir / f"{fname}.diagnostics.json"):
        if target.is_file():
            target.unlink()


def _seed_prior_concepts_from_artifacts(
    chapter: DiscoveredChapter,
    work_dir: Path,
    out_dir: Path,
    prior_concepts: list[str],
    seen_concepts: set[str],
) -> None:
    """Collect concept tags from an already-generated earlier chapter when filtering chapters."""
    bp_path = work_dir / "blueprints" / f"{chapter.slug}.json"
    tags: list[str] = []
    if bp_path.is_file():
        try:
            bp = ChapterBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
            tags = [c.tag for c in bp.concepts]
        except ValueError:
            tags = []
    if not tags:
        ch_toml = out_dir / "chapters" / _chapter_dir_name_for(chapter) / "chapter.toml"
        if ch_toml.is_file():
            try:
                ch_meta = ChapterMeta.model_validate(
                    tomllib.loads(ch_toml.read_text(encoding="utf-8"))
                )
                tags = [c.tag for c in ch_meta.concepts]
            except (OSError, tomllib.TOMLDecodeError, ValueError):
                tags = []
    for tag in tags:
        if tag not in seen_concepts:
            seen_concepts.add(tag)
            prior_concepts.append(tag)


def _generate_or_repair_drill(
    plan_item: DrillPlanItem,
    drill_id: str,
    focused_sections_md: str,
    blueprint: ChapterBlueprint,
    provider: LLMProvider,
    verifier: Verifier,
    config: GenerateConfig,
    python_version: str,
) -> tuple[DrillSpec | None, _GateOutcome, list[dict[str, Any]], int]:
    """Synthesize a single drill and run bounded targeted repair on recoverable failures."""
    p2_sys, p2_usr = build_pass2_drill_prompts(
        plan_item=plan_item,
        drill_id=drill_id,
        focused_sections_md=focused_sections_md,
        chapter_concepts=blueprint.concepts,
        profile=config.profile,
        python_version=python_version,
    )
    attempts_history: list[dict[str, Any]] = []
    repaired_delta = 0
    drill: DrillSpec | None = None

    try:
        candidate = provider.generate_structured(p2_sys, p2_usr, DrillSpec)
        drill = _normalize_generated_drill(candidate, drill_id, plan_item)
        gate = _verify_drill_candidate(
            drill, verifier, config, expected_archetype=plan_item.archetype
        )
    except StructuredOutputError as exc:
        gate = _GateOutcome(
            passed=False,
            failure_reason=f"Structured output validation failed for DrillSpec: {exc}",
        )

    if not gate.passed and not gate.quarantine_immediately:
        for retry_idx in range(config.max_retries):
            attempts_history.append(
                {
                    "attempt": retry_idx + 1,
                    "reason": gate.failure_reason,
                    "harness_result": (
                        gate.harness_result.model_dump() if gate.harness_result else None
                    ),
                }
            )
            if drill is not None:
                rep_sys, rep_usr = build_drill_repair_prompts(
                    drill=drill,
                    failure_reason=gate.failure_reason,
                    harness_result=gate.harness_result,
                    expected_archetype=plan_item.archetype,
                )
            else:
                rep_sys, rep_usr = build_pass2_schema_repair_prompts(
                    p2_sys=p2_sys,
                    p2_usr=p2_usr,
                    drill_id=drill_id,
                    expected_archetype=plan_item.archetype,
                    validation_error=gate.failure_reason,
                )
            try:
                candidate = provider.generate_structured(rep_sys, rep_usr, DrillSpec)
                drill = _normalize_generated_drill(candidate, drill_id, plan_item)
                gate = _verify_drill_candidate(
                    drill, verifier, config, expected_archetype=plan_item.archetype
                )
            except StructuredOutputError as exc:
                gate = _GateOutcome(
                    passed=False,
                    failure_reason=f"Structured output validation failed for DrillSpec: {exc}",
                )
                continue

            if gate.passed:
                repaired_delta = 1
                break
            if gate.quarantine_immediately:
                break

    if not gate.passed:
        attempts_history.append(
            {
                "attempt": len(attempts_history) + 1,
                "reason": gate.failure_reason,
                "harness_result": (
                    gate.harness_result.model_dump() if gate.harness_result else None
                ),
            }
        )

    return drill, gate, attempts_history, repaired_delta


def _collect_pack_optional_packages(out_dir: Path, chapter_dirs: list[str]) -> list[str]:
    """Collect unique optional packages across all emitted chapters' drills and lesson snippets."""
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(pkg: str) -> None:
        if pkg and pkg not in seen:
            seen.add(pkg)
            ordered.append(pkg)

    for ch_dir_name in chapter_dirs:
        ch_path = out_dir / "chapters" / ch_dir_name
        ch_toml_path = ch_path / "chapter.toml"
        if ch_toml_path.is_file():
            try:
                ch_meta = ChapterMeta.model_validate(
                    tomllib.loads(ch_toml_path.read_text(encoding="utf-8"))
                )
            except (OSError, tomllib.TOMLDecodeError, ValueError):
                ch_meta = None
            if ch_meta is not None:
                for drill_fname in ch_meta.drills:
                    drill_path = ch_path / "drills" / drill_fname
                    if drill_path.is_file():
                        try:
                            drill = DrillSpec.model_validate(
                                tomllib.loads(drill_path.read_text(encoding="utf-8"))
                            )
                        except (OSError, tomllib.TOMLDecodeError, ValueError):
                            continue
                        for pkg in drill.meta.optional_packages:
                            _add(pkg)

        lesson_path = ch_path / "lesson.md"
        if lesson_path.is_file():
            try:
                snippets = parse_runnable_snippets(lesson_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                snippets = []
            for snip in snippets:
                for pkg in snip.requires:
                    _add(pkg)

    return ordered


def _write_merged_book_toml(
    manifest: BookManifest,
    results: list[ChapterBuildResult],
    config: GenerateConfig,
) -> Path:
    """Write book.toml, merging existing chapter entries when generating a subset."""
    existing_chapters: list[str] = []
    book_toml_path = config.out_dir / "book.toml"
    if book_toml_path.is_file():
        try:
            existing_book = BookMeta.model_validate(
                tomllib.loads(book_toml_path.read_text(encoding="utf-8"))
            )
            existing_chapters = [
                ch_dir
                for ch_dir in existing_book.chapters
                if (config.out_dir / "chapters" / ch_dir / "chapter.toml").is_file()
            ]
        except (OSError, tomllib.TOMLDecodeError, ValueError):
            existing_chapters = []

    generated_set = {res.chapter_dir_name for res in results}
    existing_set = set(existing_chapters)
    active_set = generated_set | existing_set

    merged_chapters: list[str] = []
    seen_dirs: set[str] = set()
    for ch in manifest.chapters:
        dir_name = _chapter_dir_name_for(ch)
        if dir_name in active_set and dir_name not in seen_dirs:
            seen_dirs.add(dir_name)
            merged_chapters.append(dir_name)
    for dir_name in existing_chapters:
        if dir_name not in seen_dirs:
            seen_dirs.add(dir_name)
            merged_chapters.append(dir_name)

    optional_packages = _collect_pack_optional_packages(config.out_dir, merged_chapters)
    book_meta = BookMeta(
        id=manifest.id,
        title=manifest.title,
        language=config.profile.language,
        profile=config.profile.id,
        optional_packages=optional_packages,
        chapters=merged_chapters,
    )
    return write_book_toml(book_meta, config.out_dir)


def _obtain_chapter_blueprint(
    chapter: DiscoveredChapter,
    ir_md: str,
    provider: LLMProvider,
    verifier: Verifier,
    config: GenerateConfig,
    python_version: str,
    prior_concepts: list[str],
) -> tuple[ChapterBlueprint, Path, int]:
    """Load cached Pass 1 blueprint on resume or generate, verify snippets, and persist it."""
    blueprint_path = config.work_dir / "blueprints" / f"{chapter.slug}.json"
    if config.resume and blueprint_path.is_file():
        blueprint = ChapterBlueprint.model_validate_json(
            blueprint_path.read_text(encoding="utf-8")
        )
        return blueprint, blueprint_path, 0

    p1_sys, p1_usr = build_pass1_prompts(
        ir_md=ir_md,
        chapter=chapter,
        profile=config.profile,
        python_version=python_version,
        prior_concepts=list(prior_concepts),
    )
    blueprint = provider.generate_structured(p1_sys, p1_usr, ChapterBlueprint)
    repaired_lesson, snippet_repairs = _verify_and_repair_lesson_snippets(
        blueprint.lesson_md,
        provider,
        verifier,
        config,
    )
    if repaired_lesson != blueprint.lesson_md:
        blueprint = blueprint.model_copy(update={"lesson_md": repaired_lesson})
    blueprint_path.parent.mkdir(parents=True, exist_ok=True)
    blueprint_path.write_text(
        blueprint.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return blueprint, blueprint_path, snippet_repairs


def _build_chapter(
    chapter: DiscoveredChapter,
    pdf_dir: Path,
    provider: LLMProvider,
    verifier: Verifier,
    config: GenerateConfig,
    python_version: str,
    prior_concepts: list[str],
    seen_concepts: set[str],
) -> ChapterBuildResult:
    """Execute IR caching, Pass 1 blueprint, and Pass 2 drill synthesis for one chapter."""
    chapter_id = _chapter_id_for(chapter)
    chapter_dir_name = _chapter_dir_name_for(chapter)
    ir, ir_md = _load_or_extract_ir(chapter, pdf_dir, config.work_dir)

    blueprint, blueprint_path, repaired_count = _obtain_chapter_blueprint(
        chapter=chapter,
        ir_md=ir_md,
        provider=provider,
        verifier=verifier,
        config=config,
        python_version=python_version,
        prior_concepts=prior_concepts,
    )
    for concept in blueprint.concepts:
        if concept.tag not in seen_concepts:
            seen_concepts.add(concept.tag)
            prior_concepts.append(concept.tag)

    if config.blueprint_only:
        return ChapterBuildResult(
            chapter_id=chapter_id,
            chapter_dir_name=chapter_dir_name,
            verified_drills=[],
            quarantined_drills=[],
            repaired_count=repaired_count,
            blueprint_path=blueprint_path,
        )

    verified_pairs: list[tuple[str, DrillSpec]] = []
    verified_drills: list[str] = []
    quarantined_drills: list[str] = []
    out_drills_dir = config.out_dir / "chapters" / chapter_dir_name / "drills"

    for idx, plan_item in enumerate(blueprint.drill_plans, start=1):
        slug = _safe_drill_slug(plan_item.slug)
        fname = f"{idx:02d}-{slug}.toml"
        drill_id = f"{chapter_id}-{idx:02d}-{slug}"
        existing_path = out_drills_dir / fname

        if config.resume:
            existing_drill = _try_load_verified_existing_drill(
                existing_path,
                verifier,
                config,
                expected_archetype=plan_item.archetype,
            )
            if existing_drill is not None:
                verified_pairs.append((fname, existing_drill))
                verified_drills.append(fname)
                continue

        focused_md = _slice_ir_sections(ir, ir_md, plan_item.section_ids)
        drill, gate, attempts_history, drill_repaired = _generate_or_repair_drill(
            plan_item=plan_item,
            drill_id=drill_id,
            focused_sections_md=focused_md,
            blueprint=blueprint,
            provider=provider,
            verifier=verifier,
            config=config,
            python_version=python_version,
        )
        repaired_count += drill_repaired

        if gate.passed:
            assert drill is not None
            _clear_stale_quarantine(config.work_dir, chapter_dir_name, fname)
            write_drill_toml(drill, existing_path)
            verified_pairs.append((fname, drill))
            verified_drills.append(fname)
        else:
            if existing_path.is_file():
                existing_path.unlink()
            _quarantine_drill(
                work_dir=config.work_dir,
                chapter_id=chapter_id,
                chapter_dir_name=chapter_dir_name,
                fname=fname,
                drill_id=drill_id,
                drill=drill,
                gate=gate,
                attempts_history=attempts_history,
            )
            quarantined_drills.append(fname)

    chapter_meta = ChapterMeta(
        id=chapter_id,
        number=chapter.number,
        title=chapter.title,
        slug=chapter.slug,
        source_file=chapter.source_file,
        concepts=blueprint.concepts,
        drills=verified_drills,
    )
    write_chapter_pack(chapter_meta, blueprint.lesson_md, verified_pairs, config.out_dir)

    return ChapterBuildResult(
        chapter_id=chapter_id,
        chapter_dir_name=chapter_dir_name,
        verified_drills=verified_drills,
        quarantined_drills=quarantined_drills,
        repaired_count=repaired_count,
        blueprint_path=blueprint_path,
    )


def generate_book_pack(
    pdf_dir: Path,
    provider: LLMProvider,
    config: GenerateConfig,
    verifier: Verifier | None = None,
) -> list[ChapterBuildResult]:
    """Run two-pass extraction, blueprint synthesis, drill generation, repair, and quarantine."""
    active_verifier = _resolve_verifier(config, verifier)
    manifest = scan_pdf_dir(pdf_dir)
    if not manifest.chapters:
        raise ValueError(f"No chapters discovered in {pdf_dir}")

    selected_chapters = (
        [ch for ch in manifest.chapters if ch.number in config.chapters]
        if config.chapters is not None
        else list(manifest.chapters)
    )
    if config.chapters is not None and not selected_chapters:
        raise ValueError(f"No chapters matched selection {sorted(config.chapters)}")

    config.work_dir.mkdir(parents=True, exist_ok=True)
    (config.work_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )

    python_version = _detect_python_version(config.runtime_bin)
    selected_numbers = {ch.number for ch in selected_chapters}
    prior_concepts: list[str] = []
    seen_concepts: set[str] = set()
    results: list[ChapterBuildResult] = []

    for chapter in manifest.chapters:
        if chapter.number not in selected_numbers:
            _seed_prior_concepts_from_artifacts(
                chapter, config.work_dir, config.out_dir, prior_concepts, seen_concepts
            )
            continue

        results.append(
            _build_chapter(
                chapter=chapter,
                pdf_dir=pdf_dir,
                provider=provider,
                verifier=active_verifier,
                config=config,
                python_version=python_version,
                prior_concepts=prior_concepts,
                seen_concepts=seen_concepts,
            )
        )

    if not config.blueprint_only:
        _write_merged_book_toml(manifest, results, config)

    return results
