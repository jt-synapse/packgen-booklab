"""Structured prompt builders for Pass 1 blueprints, Pass 2 drills, and targeted repair."""

from __future__ import annotations

from pydantic import BaseModel

from packgen.profiles.base import BookProfile
from packgen.schemas import (
    ConceptSpec,
    DiscoveredChapter,
    DrillPlanItem,
    DrillSpec,
    HarnessResult,
    RunnableSnippet,
)


class RepairedSnippet(BaseModel):
    """Structured output returned when repairing a failing lesson.md runnable snippet."""

    code: str


_INSPECT_KIT_API_SPEC = """
`inspect_kit` Runtime Inspection API (for optional `[inspect].script`):
- `import inspect_kit` is available automatically inside `[inspect].script`.
- Emit one or more structured panels via `inspect_kit.emit(panel_name, payload)` where `panel_name` is typically `"bytecode"`, `"memory"`, or `"unicode"`.
  - If `[inspect]` is provided, running `[inspect].script` MUST emit at least one non-null, non-empty panel.
- `inspect_kit.bytecode(target)`: dynamically disassembles a code string, function, or code object using `dis.get_instructions` for the active Python interpreter.
  Example: `inspect_kit.emit("bytecode", inspect_kit.bytecode("t[2] += [50, 60]"))`
- `inspect_kit.memory(items_dict)`: inspects `{"label": obj, ...}` for `type`, `id_hex`, `size_bytes`, `mutable`, `repr`, and `shared_with` aliasing.
  Example: `inspect_kit.emit("memory", inspect_kit.memory({"a": obj_a, "b": obj_b}))`
- `inspect_kit.unicode(text, encodings=("utf-8", "cp1252", "utf-16le"))`: inspects Unicode code points, names/categories, and encoded byte hex/lengths. `text` MUST be a Python `str` (NEVER pass `bytes`).
  Example: `inspect_kit.emit("unicode", inspect_kit.unicode("café"))`
- Execution globals inside `[inspect].script`:
  - In `implement` / `refactor` drills: `submission` is injected as the loaded submission module (e.g. `submission.FrenchDeck`).
  - In `predict` drills: top-level globals bound by `predict.snippet` before any exception are injected directly (you may also pass code strings to `inspect_kit.bytecode(...)`).
""".strip()

_PYTHON_314_BYTECODE_RULES = """
Python 3.14-Safe Bytecode Rules (Mandatory):
- NEVER hardcode CPython 3.10 opcode names (such as `INPLACE_ADD`, `LOAD_FAST_CHECK`, etc.) or fixed instruction byte offsets in questions, choices, explanations, tests, or `[inspect].script`.
- CPython 3.11-3.14+ changed bytecode opcodes (for example, `BINARY_OP` handles augmented assignment `+=`). Always inspect bytecode dynamically via `inspect_kit.bytecode(...)` or `dis.get_instructions(...)`.
""".strip()

_ARCHETYPE_TABLE_RULES = """
Locked v1 `DrillSpec` Schema & Archetype Table Rules (Mandatory):
- `schema_version` MUST be `1`.
- `meta.difficulty` MUST be integer `1`, `2`, or `3`.
- `[meta]` and `[prompt]` are required on ALL archetypes.
- `[code]` (`starter_code`, `solution_code`, `test_code`) is REQUIRED and ONLY allowed when `meta.archetype` is `"implement"` or `"refactor"`. Set `predict` to `null` (`None`).
  - Starter-Must-Fail Rule: `code.starter_code` MUST fail verification (either by failing `code.test_code` or by violating `[ast_rules]`). Never emit a pre-solved `starter_code`.
  - `code.solution_code` MUST pass all tests/doctests in `code.test_code` AND all `[ast_rules]`.
  - `code.test_code` accepts doctest blocks (`>>> ...`) and/or `def test_*():` functions / top-level `assert` statements executed directly inside the submission module's namespace (NEVER `import submission` or reference `submission.<name>` inside `test_code`—call symbols directly). Prefer doctests (`>>> expr\nexpected`) or include explicit diff messages (`assert got == expected, f"got {got!r}"`) so failures are self-explanatory.
  - Concurrency / timing drills: keep sleeps very short (`0.01s–0.05s`) so runs finish well within the `5s` timeout. Because submission code is loaded dynamically in memory, macOS `spawn` cannot pickle user-defined functions across `multiprocessing` / `ProcessPoolExecutor`—use `ThreadPoolExecutor`, `threading`, `asyncio`, or stdlib/builtin callables (e.g., `math.isqrt`, `sum`, `pow`) as `ProcessPoolExecutor` targets.
- `[ast_rules]` is optional on `"implement"` and `"refactor"`, and FORBIDDEN (`null`/`None`) on `"predict"`.
  - Supported fields: `require_nodes`, `forbid_nodes`, `require_calls`, `forbid_calls`, `require_operators`, `forbid_operators`, `require_keyword_args` (`[{"call": "...", "kwarg": "..."}]`).
  - `require_nodes` / `forbid_nodes` MUST contain ONLY exact PascalCase Python `ast` class names (e.g., `ListComp`, `DictComp`, `SetComp`, `GeneratorExp`, `For`, `With`, `Match`, `FunctionDef`)—NEVER lowercase keywords (like `with`) or predicate/bracket syntax (like `FunctionDef[name='__bool__']`). To forbid specific calls (`map`, `filter`, `append`), use `forbid_calls`, NEVER `forbid_nodes: ["Call"]`.
  - `require_calls` / `forbid_calls` match ONLY bare function or attribute call names (e.g., `"setdefault"`, `"append"`, `"map"`, `"__setattr__"`), NEVER dotted paths (`"ThreadPoolExecutor.map"`, `"super().__setattr__"`), decorators (`"classmethod"`), or type annotations (`"ClassVar"`).
- `[predict]` is REQUIRED and ONLY allowed when `meta.archetype == "predict"`. Set `code` and `ast_rules` to `null` (`None`).
  - `predict.snippet` must be self-contained executable Python.
  - `answer_mode == "choice"`: non-empty `choices`, 0-based `correct_choice`, `expected_output` null/unused; if `expected_exception` is non-empty the snippet must raise that exact exception class, otherwise it must raise no exception.
  - `answer_mode == "exact_output"`: `expected_output` must match the snippet's stripped `stdout` and the snippet must raise no exception. Output MUST be 100% deterministic across processes (`PYTHONHASHSEED` randomizes `set` iteration order—always print `sorted(...)` for sets or use `answer_mode == "choice"`).
  - `answer_mode == "exception"`: `expected_exception` must be the exact exception class name raised by `predict.snippet`.
- Top-level `[inspect]` (`{"script": "..."}`) is optional on ANY archetype (`implement`, `refactor`, or `predict`).
""".strip()


def format_harness_diagnostics(result: HarnessResult | None) -> str:
    """Format a HarnessResult into concise, exact diagnostic lines for repair prompts."""
    if result is None:
        return "No harness execution output available."

    lines = [
        f"mode: {result.mode}",
        f"passed: {result.passed}",
        f"python_version: {result.python_version}",
    ]
    if result.error:
        lines.append(f"error: {result.error}")
    if result.missing_optional_packages:
        lines.append(
            "missing_optional_packages: " + ", ".join(result.missing_optional_packages)
        )
    if result.ast_check is not None:
        lines.append(f"ast_check.passed: {result.ast_check.passed}")
        if result.ast_check.violations:
            lines.append("ast_check.violations:")
            lines.extend(f"  - {v}" for v in result.ast_check.violations)
    if result.test_results is not None:
        lines.append(
            f"test_results.passed: {result.test_results.passed} (total={result.test_results.total})"
        )
        if result.test_results.failures:
            lines.append("test_results.failures:")
            lines.extend(f"  - {f.name}: {f.error}" for f in result.test_results.failures)
    if result.predict_result is not None:
        pr = result.predict_result
        lines.append(
            "predict_result: "
            f"correct={pr.correct}, answer_mode={pr.answer_mode!r}, "
            f"expected={pr.expected!r}, actual_output={pr.actual_output!r}, "
            f"actual_exception={pr.actual_exception!r}"
        )
    if result.inspect_panels is not None:
        non_empty = [
            k
            for k, v in result.inspect_panels.items()
            if v is not None and (not isinstance(v, (dict, list, str, tuple, set)) or len(v) > 0)
        ]
        lines.append(f"inspect_panels non-empty keys: {non_empty}")
    if result.stdout.strip():
        lines.append(f"stdout:\n{result.stdout.strip()}")
    if result.stderr.strip():
        lines.append(f"stderr:\n{result.stderr.strip()}")
    return "\n".join(lines)


def build_pass1_prompts(
    ir_md: str,
    chapter: DiscoveredChapter,
    profile: BookProfile,
    python_version: str,
    prior_concepts: list[str],
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for Pass 1 ChapterBlueprint synthesis."""
    chapter_id = f"ch{chapter.number:02d}"
    mix_desc = ", ".join(f"{k}={v}" for k, v in profile.archetype_mix.items())
    inspectors_desc = ", ".join(profile.inspector_kinds) or "none"

    system_prompt = (
        f"{profile.system_rubric.strip()}\n\n"
        f"Target Runtime: Python {python_version}\n"
        f"Profile ID: {profile.id} (language={profile.language})\n\n"
        "Pass 1 Task — Produce a `ChapterBlueprint` JSON object with:\n"
        f"1. `chapter_id`: exact string `{chapter_id}`.\n"
        "2. `concepts`: ordered list of `{tag, title, prerequisites}` covering the chapter's core ideas. "
        "Tags should be concise lowercase kebab-case; `prerequisites` may reference earlier tags in this chapter or provided prior chapter concepts.\n"
        "3. `lesson_md`: concise, original, paraphrased Markdown lesson notes paired with self-contained runnable Python examples using ONLY this exact fence header grammar:\n"
        '   ```python runnable id="chXX-exNN" [requires="pkg1,pkg2"] [expect_error="ExceptionName"]\n'
        "   - Every runnable snippet MUST be an executable script (using `print(...)` or `assert`), NEVER `>>>` REPL prompts.\n"
        "   - Use `expect_error=\"...\"` for intentional exception demonstrations instead of wrapping in `try/except`.\n"
        f"4. `drill_plans`: {profile.target_drills_min} to {profile.target_drills_max} balanced drills "
        f"(target mix: {mix_desc}; available inspector kinds: {inspectors_desc}).\n"
        "   - Each item MUST reference matching `section_ids` from the `<!-- section: SXX | pages: ... -->` markers in the chapter IR.\n"
        "   - Keep `slug` lowercase kebab-case without a leading number prefix.\n"
        "   - Keep `difficulty` as integer `1` (intro), `2` (intermediate), or `3` (advanced).\n"
        "   - For `refactor` drills, describe the intended structural rule in `ast_rule_intent`.\n\n"
        f"{_PYTHON_314_BYTECODE_RULES}"
    )

    prior_str = ", ".join(prior_concepts) if prior_concepts else "None (first chapter)"
    user_prompt = (
        f"Chapter Metadata:\n"
        f"- chapter_id: {chapter_id}\n"
        f"- number: {chapter.number}\n"
        f"- title: {chapter.title}\n"
        f"- slug: {chapter.slug}\n"
        f"- source_file: {chapter.source_file}\n"
        f"- prior_concepts: {prior_str}\n\n"
        f"Extracted Chapter IR Markdown:\n"
        f"{ir_md}"
    )
    return system_prompt, user_prompt


def build_snippet_repair_prompts(
    snippet: RunnableSnippet,
    harness_result: HarnessResult,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) to repair a failing lesson.md runnable snippet."""
    system_prompt = (
        "You are repairing a single runnable Python snippet extracted from a curriculum `lesson.md`.\n"
        "Return a `RepairedSnippet` JSON object with a single `code` string containing valid, "
        "self-contained Python code (with NO markdown triple-backtick fences).\n"
        "Rules:\n"
        "- Preserve the educational intent of the snippet.\n"
        "- Do NOT use `>>>` doctest prompts; write executable Python statements.\n"
        "- If `expect_error` is specified, the repaired code MUST raise that exact exception class name.\n"
        "- If `expect_error` is None, the repaired code MUST execute cleanly and exit with zero errors.\n\n"
        f"{_PYTHON_314_BYTECODE_RULES}"
    )
    user_prompt = (
        f"Repair snippet `{snippet.id}`.\n"
        f"- requires: {snippet.requires}\n"
        f"- expect_error: {snippet.expect_error!r}\n\n"
        f"Current snippet code:\n```python\n{snippet.code}\n```\n\n"
        f"Harness Diagnostics:\n{format_harness_diagnostics(harness_result)}"
    )
    return system_prompt, user_prompt


def build_pass2_drill_prompts(
    plan_item: DrillPlanItem,
    drill_id: str,
    focused_sections_md: str,
    chapter_concepts: list[ConceptSpec],
    profile: BookProfile,
    python_version: str,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for Pass 2 single-drill DrillSpec synthesis."""
    system_prompt = (
        f"{profile.system_rubric.strip()}\n\n"
        f"Target Runtime: Python {python_version}\n"
        f"Profile ID: {profile.id} (language={profile.language})\n\n"
        "Pass 2 Task — Synthesize one complete, original, self-contained `DrillSpec` matching the Drill Plan Item.\n\n"
        f"{_ARCHETYPE_TABLE_RULES}\n\n"
        f"{_INSPECT_KIT_API_SPEC}\n\n"
        f"{_PYTHON_314_BYTECODE_RULES}"
    )

    concepts_summary = "\n".join(
        f"- {c.tag}: {c.title} (prerequisites: {c.prerequisites})"
        for c in chapter_concepts
    ) or "- (none listed)"

    inspector_guidance = (
        f"Include `[inspect].script` using `inspect_kit` for kind `{plan_item.inspector_kind}`."
        if plan_item.inspector_kind != "none"
        else "Set `inspect` to null unless runtime inspection genuinely clarifies this drill."
    )

    user_prompt = (
        f"Synthesize `DrillSpec` with exact `meta.id = {drill_id!r}`:\n"
        f"- title: {plan_item.title}\n"
        f"- concept_tag: {plan_item.concept_tag}\n"
        f"- archetype: {plan_item.archetype}\n"
        f"- difficulty: {plan_item.difficulty}\n"
        f"- section_ids: {plan_item.section_ids}\n"
        f"- learning_objective: {plan_item.learning_objective}\n"
        f"- ast_rule_intent: {plan_item.ast_rule_intent or '(none)'}\n"
        f"- inspector_kind: {plan_item.inspector_kind} ({inspector_guidance})\n"
        f"- optional_packages: {plan_item.optional_packages}\n\n"
        f"Chapter Concepts:\n{concepts_summary}\n\n"
        f"Focused Textbook IR Sections:\n{focused_sections_md}"
    )
    return system_prompt, user_prompt


def build_drill_repair_prompts(
    drill: DrillSpec,
    failure_reason: str,
    harness_result: HarnessResult | None,
    expected_archetype: str | None = None,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for targeted repair of a failing DrillSpec."""
    target_archetype = expected_archetype or drill.meta.archetype
    system_prompt = (
        "You are repairing a single `DrillSpec` that failed deterministic verification.\n"
        "Return a complete, repaired `DrillSpec` JSON object.\n"
        "Rules:\n"
        "- Preserve `meta.id`, `meta.concept_tag`, the required `meta.archetype`, and overall pedagogical goal.\n"
        "- Fix the exact cause of failure reported in the diagnostics:\n"
        "  - If `meta.archetype` mismatched the plan, restore the required `meta.archetype` and its matching tables (`code`/`ast_rules` vs `predict`).\n"
        "  - If `solution_code` failed tests or AST rules, fix `solution_code`, `test_code`, or `ast_rules`.\n"
        "  - If `starter_code` unexpectedly passed verification (pre-solved starter), update `starter_code` so it clearly fails `test_code` or violates `ast_rules`.\n"
        "  - If `[predict]` mismatched `expected_output` or `expected_exception`, align `predict` fields with the snippet's actual runtime behavior.\n"
        "  - If `[inspect]` emitted no non-empty panel or errored, fix `inspect.script` using `inspect_kit.emit(...)`.\n\n"
        f"{_ARCHETYPE_TABLE_RULES}\n\n"
        f"{_INSPECT_KIT_API_SPEC}\n\n"
        f"{_PYTHON_314_BYTECODE_RULES}"
    )

    user_prompt = (
        f"Drill `{drill.meta.id}` (required meta.archetype={target_archetype!r}, "
        f"current meta.archetype={drill.meta.archetype!r}) failed verification.\n"
        f"Failure Reason: {failure_reason}\n\n"
        f"Harness Diagnostics:\n{format_harness_diagnostics(harness_result)}\n\n"
        f"Current DrillSpec JSON:\n{drill.model_dump_json(indent=2)}"
    )
    return system_prompt, user_prompt


def build_pass2_schema_repair_prompts(
    p2_sys: str,
    p2_usr: str,
    drill_id: str,
    expected_archetype: str,
    validation_error: str,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) to repair Pass 2 output that failed schema validation."""
    user_prompt = (
        f"{p2_usr}\n\n"
        f"Previous Pass 2 attempt for `{drill_id}` "
        f"(required meta.archetype={expected_archetype!r}) failed JSON / schema validation:\n"
        f"{validation_error}\n\n"
        "Return a valid `DrillSpec` JSON object satisfying all schema and archetype invariants."
    )
    return p2_sys, user_prompt
