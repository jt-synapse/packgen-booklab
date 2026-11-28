# Design Specification: Reusable Textbook PDF-to-Pack Generator (`packgen`) & Shared Verification Harness

**Date:** 2026-11-28  
**Project Size:** Full Project (Milestone 1 of 2 — Reusable Curriculum Pipeline + Shared Harness + Live-Generated & Verified *Fluent Python* Ch 1–4 Packs; Milestone 2 builds the Tauri Desktop Trainer consuming these exact locked contracts)  
**Target Repo Spec Path (committed at repo init):** `docs/specs/2026-11-28-packgen-design.md`  
**Reference:** [design_concept.md](file:///Users/synapse/personal/code_book/design_concept.md)

---

## 1. Intent & Why

Static reading of dense technical textbooks like *Fluent Python, 2nd Edition* builds passive recognition rather than active recall and muscle memory. The overarching goal is an offline interactive desktop studio where every textbook chapter becomes concise concept notes, runnable examples, idiomatic implementation/refactoring drills, and live CPython internals inspectors backed by spaced repetition.

Rather than hand-authoring one textbook in a bespoke format, **Milestone 1** builds the reusable **PDF-to-Pack Generator (`packgen`)** and the **shared deterministic execution/grading harness (`harness/runner.py`)** first. Pointing `packgen` at any folder of chapter PDFs structured like this workspace (`<N>. <Chapter Title> _ <Book Title>.pdf`) produces a portable, verified curriculum pack that the Milestone 2 Tauri desktop app consumes directly—and that anyone using the open-source repository can run on their own legitimately owned technical textbooks (Python, Rust, Go, Systems, etc.).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Reusable folder-of-PDFs ingestion:** Automatically discover, order, and classify chapter PDFs from a local directory (matching `<N>. <Chapter> _ <Book>.pdf` as well as standard numbered patterns and optional `book-source.toml` overrides), skipping non-chapter files (`Index`, `Preface`, `Colophon`, etc.).
- **Deterministic, layout-aware PDF extraction (`packgen extract`):** Produce a clean, inspectable **Chapter Intermediate Representation (IR)** that handles real publisher/Chrome-printed PDF quirks: Unicode `U+2010` soft-hyphenation, running headers/footers, monospace code span/block detection, indentation preservation, and cross-page (`\x0c`) code/doctest stitching.
- **Hybrid CLI workflow:**
  - `extract` and `validate` are **100% offline and deterministic** (zero LLM dependencies or network calls).
  - `generate` uses **Direct Cloud LLM API adapters** (Gemini + OpenAI-compatible, covering OpenAI, OpenRouter, and local Ollama) in a **two-pass pedagogical pipeline** (single-pass whole-chapter Blueprint + `lesson.md` → Per-Drill Synthesis + Targeted Repair).
  - Intermediate IR and Blueprint artifacts live as inspectable files under `.work/` so a user or coding agent can review, edit, or hand-author drills and run `packgen validate`.
- **Zero broken drills shipped:** Every drill emitted into `curriculum/` passes deterministic verification through `harness/runner.py` (valid schema, passing solution/expected output, failing starter for `implement`/`refactor`, valid `inspect` output).
- **Single shared execution contract:** `harness/runner.py` is the single source of truth for running drills, grading `predict` answers, executing `lesson.md` snippets, and producing inspector JSON—used identically by `packgen validate` and Milestone 2's Tauri Rust backend.
- **Python 3.14-safe internals inspection:** Bytecode, memory/identity, and Unicode/bytes inspectors emit dynamic structured JSON for the active CPython interpreter rather than asserting CPython 3.10 opcode names.
- **Open-source-ready repository:** Clean `.gitignore` from commit zero (no copyrighted PDFs, extracted IRs, or book-derived packs in git), accompanied by a small original sample pack (`examples/sample-python-pack/`) for CI and onboarding.
- **Milestone 1 Deliverable:** Tested `packgen` CLI + shared `harness/runner.py` + end-to-end live-generated and verified *Fluent Python, 2nd Edition* **Chapters 1–4** curriculum pack in local `curriculum/fluent-python-2e/`.

### Non-Goals (Milestone 1)
- Building the Tauri / React / CodeMirror 6 / SQLite desktop UI (Milestone 2; its exact pack & harness contract is locked here).
- OCR for scanned image-only PDFs (targeted at digital/tagged text PDFs like Chrome/O'Reilly prints and publisher ebooks).
- Section-chunked Pass 1 summarization for small-context local models (Pass 1 assumes large-context cloud models that hold a full ~80-page chapter in one pass).
- Non-Python execution verifiers in v1 (the `BookProfile` + `Verifier` boundary is language-agnostic; `python` is the concrete verifier built in Milestone 1).
- Runtime LLM calls inside the future desktop app.

### Anti-Goals
- **No copyrighted material in git history:** `*.pdf`, `.work/`, `curriculum/`, `.env`, and `*.db` are gitignored from commit zero. Prompts in `fluent_python.toml` also instruct paraphrased explanations and original/adapted exercises rather than verbatim book copying.
- **No brittle regex/substring grading:** Refactoring drills are graded strictly via Python's `ast` module plus behavioral tests.
- **No hardcoded CPython 3.10 opcode assertions:** Python 3.11–3.14 changed opcodes (e.g., `INPLACE_ADD` → `BINARY_OP (+=)`). Bytecode inspectors and `predict` drills must work across CPython 3.10–3.14+.
- **No shared mutable state across runs:** Every drill/snippet run executes in an isolated `python3` subprocess inside a fresh temporary directory with a hard timeout.

---

## 3. Constraints & Environment

- **Local Toolchain (verified):** `uv` 0.13.9, `python3` 3.14.7, `rustc` 1.99.1, `pnpm`, `bun`, `pdftotext`/`pdfinfo`.
- **Workspace Contents:** `/Users/synapse/personal/code_book` currently holds 24 chapter PDFs + `Index` PDF (~125 MB total) + `design_concept.md`, with no git repository yet.
- **Zero-Dependency Harness Constraint:** `harness/runner.py` MUST run on any user's target Python environment (`>= 3.10`) with **zero third-party pip packages**.
  - *Builder Call:* Use stdlib `tomllib` on Python `>= 3.11`, and also accept `--drill-json <path>` (pre-parsed by `packgen` or Tauri Rust) so Python `3.10` targets work with zero third-party deps.
- **`packgen` Dependencies (managed via `uv` in `pyproject.toml`):**
  - Core: `pymupdf` (`fitz`), `pydantic>=2.0`, `tomli-w`, `typer`, `rich`, `google-genai`, `openai`.
  - Optional dependency group for full Ch 1–4 runtime verification: `[project.optional-dependencies] book-fluent = ["numpy", "pyuca"]`.
  - Dev group: `pytest`, `ruff`.
- **Subprocess Safety:** Default timeout `5s` per run (`--timeout`); `PYTHONDONTWRITEBYTECODE=1`; isolated `tempfile.TemporaryDirectory()` working directory; upfront optional-package checks via `importlib.util.find_spec`.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Outcome |
| :--- | :--- | :--- | :--- |
| **1. Two-Pass Pedagogical Pipeline (Font-Aware IR → Blueprint → Per-Drill Synthesis & Targeted Repair)** | PyMuPDF font-aware extraction builds a reusable Chapter IR; Pass 1 generates `chapter.toml`, `lesson.md`, and a drill blueprint in one large-context cloud call; Pass 2 synthesizes each drill with focused section context, validates via `harness/runner.py`, and repairs only failing drills (up to N retries). | Slightly more modules (~6–8) and multiple small API calls per chapter, in exchange for sharp drill precision on 40–80p chapters, cheap targeted repair, resumable caching, human/agent editability between stages, and clean `BookProfile` reuse. | **Selected** |
| **2. Single-Shot Whole-Chapter Generation** | Export PDF via `pymupdf4llm` and generate `chapter.toml`, `lesson.md`, and all drills in one monolithic structured LLM call. | Smallest codebase and fewest API calls, but degrades code/test accuracy on long chapters (Ch 2 is 79 pages), hits output-token ceilings, mangles cross-page doctests, and makes partial retries awkward. | Rejected |
| **3. Verbatim Snippet-Harvesting First** | Deterministically extract and execute verbatim book listings first, restricting the LLM to masking/wrapping pre-verified snippets. | High verbatim fidelity, but breaks on partial listings/companion-repo snippets, struggles with `refactor` drills ("before" code isn't verbatim), and generalizes poorly to conceptual/other-language books. | Rejected |

---

## 5. System Architecture & Component Design

### 5.1 Repository & Directory Layout

Initialize git directly in `/Users/synapse/personal/code_book` with `.gitignore` excluding `*.pdf`, `.work/`, `curriculum/`, `.env`, `.venv/`, `__pycache__/`, `*.db` from commit zero:

```text
/Users/synapse/personal/code_book/
├── .gitignore                        # Ignores *.pdf, .work/, curriculum/, .env, .venv/, *.db
├── pyproject.toml                    # uv project: packgen deps + book-fluent optional group + dev deps
├── docs/
│   └── specs/
│       └── 2026-11-28-packgen-design.md
├── harness/                          # ZERO-DEPENDENCY shared execution/grading engine (Milestone 1 + 2)
│   ├── __init__.py
│   ├── runner.py                     # CLI: --mode drill | predict | inspect | snippet
│   ├── ast_checker.py                # Declarative AST rule engine
│   ├── test_exec.py                  # Isolated doctest + assert/test_* runner
│   └── inspect_kit.py                # Dynamic bytecode (dis), memory/id, Unicode/bytes JSON helpers
├── packgen/                          # Reusable PDF-to-Pack CLI package
│   ├── __init__.py
│   ├── cli.py                        # typer commands: scan, extract, generate, validate
│   ├── schemas.py                    # Pydantic models: BookManifest, ChapterIR, Blueprint, DrillSpec, etc.
│   ├── discovery.py                  # PDF folder scanner, filename/metadata parser, skip rules
│   ├── extractor.py                  # Font-aware PyMuPDF extractor, U+2010 de-hyphenation, code stitcher
│   ├── profiles/                     # Reusable textbook profiles
│   │   ├── __init__.py
│   │   ├── base.py                   # BookProfile & Verifier protocol
│   │   ├── fluent_python.toml        # Fluent Python 2e rubric, archetypes, Python 3.14-safe guidance
│   │   └── generic_python.toml       # Default profile for any Python textbook
│   ├── providers/                    # Direct Cloud LLM API adapters
│   │   ├── __init__.py
│   │   ├── base.py                   # LLMProvider protocol + retry/rate-limit handling
│   │   ├── gemini.py                 # google-genai structured output adapter
│   │   └── openai_compat.py          # openai SDK adapter (OpenAI, OpenRouter, Ollama via base_url)
│   ├── generator.py                  # Pass 1 (blueprint + lesson) & Pass 2 (per-drill + repair loop)
│   ├── serializer.py                 # Canonical TOML/Markdown pack writer (tomli-w)
│   └── validator.py                  # Orchestrates harness/runner.py over packs (solutions, starters, snippets)
├── examples/
│   └── sample-python-pack/           # Small original open-source sample pack (committed for CI & demos)
├── curriculum/                       # Gitignored local generated packs (e.g. curriculum/fluent-python-2e/)
├── .work/                            # Gitignored working cache (manifest, IR, blueprints, quarantined failures)
└── tests/                            # Unit + integration tests (synthetic fixtures + real Ch 1-4 PDF tests)
```

*(Builder Call: Leave the 25 existing PDFs in `/Users/synapse/personal/code_book` untouched and gitignored; `packgen scan .` works immediately against the workspace root.)*

---

### 5.2 Portable Curriculum Pack Schema (v1 Contract — Locked for Milestone 1 & 2)

#### `book.toml`
```toml
schema_version = 1
id = "fluent-python-2e"
title = "Fluent Python, 2nd Edition"
language = "python"
profile = "fluent-python"
min_runtime_version = "3.10"
optional_packages = ["numpy", "pyuca"]

chapters = [
  "ch01-the-python-data-model",
  "ch02-an-array-of-sequences",
  "ch03-dictionaries-and-sets",
  "ch04-unicode-text-versus-bytes",
]
```

#### `chapters/<chapter_dir>/chapter.toml`
```toml
schema_version = 1
id = "ch01"
number = 1
title = "The Python Data Model"
slug = "the-python-data-model"
source_file = "1. The Python Data Model _ Fluent Python, 2nd Edition.pdf"

[[concepts]]
tag = "data-model-dunders"
title = "Special Methods & Pythonic Protocols"
prerequisites = []

[[concepts]]
tag = "sequence-protocol-getitem"
title = "Implicit Iteration & Slicing via __getitem__"
prerequisites = ["data-model-dunders"]

drills = [
  "01-french-deck.toml",
  "02-vector-2d.toml",
  "03-truthiness-and-len-fastpath.toml",
]
```

#### `chapters/<chapter_dir>/lesson.md` — Locked Runnable Snippet Fence Grammar
Concise Markdown concept notes with runnable code fences parsed identically by `packgen` and Milestone 2's Markdown renderer:

````markdown
```python runnable id="ch01-ex01"
import collections
Card = collections.namedtuple('Card', ['rank', 'suit'])
print(Card('7', 'diamonds'))
```

```python runnable id="ch02-ex05" requires="numpy"
import numpy as np
a = np.arange(12).reshape(3, 4)
print(a.shape)
```

```python runnable id="ch02-ex08" expect_error="TypeError"
t = (1, 2, [30, 40])
t[2] += [50, 60]
```
````

- **Fence attributes (`key="value"`):**
  - `runnable` (required marker)
  - `id="..."` (required unique ID within chapter)
  - `requires="pkg1,pkg2"` (optional comma-separated third-party packages; triggers clean `missing_optional_packages` handling if uninstalled)
  - `expect_error="ExceptionClassName"` (optional; expects the snippet to raise that exception rather than exiting 0—ideal for intentional `TypeError`/`UnicodeEncodeError` demos without noisy `try/except` wrappers)
- Snippets must be self-contained executable scripts (not raw `>>>` doctests).

#### `chapters/<chapter_dir>/drills/NN-<slug>.toml` — Locked Drill Schema

Clean separation of concerns across all three archetypes:
- `[meta]` and `[prompt]` are **required on all archetypes**.
- `[code]` is **required for `implement` and `refactor`**, and **omitted for `predict`**.
- `[ast_rules]` is **optional** (primarily used by `refactor`, allowed on `implement`, omitted on `predict`).
- `[predict]` is **required for `predict`**, and **omitted for `implement`/`refactor`**.
- `[inspect]` is **optional top-level on ALL archetypes** (`implement`, `refactor`, and `predict`) so any drill can render live CPython internals panels!

```toml
schema_version = 1

[meta]
id = "ch01-01-french-deck"
title = "Implement a Pythonic FrenchDeck"
concept_tag = "sequence-protocol-getitem"
archetype = "implement"          # implement | refactor | predict
difficulty = 1                   # 1 | 2 | 3
book_section = "A Pythonic Card Deck"
optional_packages = []           # e.g. ["numpy"]

[prompt]
statement = """
Implement `FrenchDeck` with `__len__` and `__getitem__` so instances support
`len(deck)`, indexing, slicing, iteration, `reversed(deck)`, and `in`.
"""
hints = [
  "Store a list of `Card(rank, suit)` instances on `self._cards` in `__init__`.",
  "Delegate `__getitem__(self, position)` directly to `self._cards[position]` so slicing works automatically.",
]

# Required for `implement` and `refactor`; omitted for `predict`
[code]
starter_code = """..."""
solution_code = """..."""
test_code = """..."""            # doctest blocks (>>> ...) and/or test_*() / assert statements

# Optional (primarily `refactor`; omitted when empty)
[ast_rules]
require_nodes = []               # e.g. ["ListComp"]
forbid_nodes = []                # e.g. ["For"]
require_calls = []               # e.g. ["setdefault"]
forbid_calls = []                # e.g. ["append"]
require_operators = []           # e.g. ["BitAnd"]
forbid_operators = []
require_keyword_args = []        # e.g. [{ call = "open", kwarg = "encoding" }]

# Required for `predict`; omitted for `implement` / `refactor`
[predict]
snippet = """
t = (1, 2, [30, 40])
t[2] += [50, 60]
"""
question = "What happens to `t` after executing this snippet?"
answer_mode = "choice"           # choice | exact_output | exception
choices = [
  "Raises TypeError and leaves t unchanged as (1, 2, [30, 40])",
  "Raises TypeError AND mutates t to (1, 2, [30, 40, 50, 60])",
  "Succeeds and sets t to (1, 2, [30, 40, 50, 60])",
]
correct_choice = 1               # 0-based index when answer_mode == "choice"
expected_output = ""             # required when answer_mode == "exact_output"
expected_exception = "TypeError" # required when answer_mode == "exception" (optional check on choice)
explanation = "In-place list extension succeeds before tuple item assignment raises TypeError."

# Optional top-level table for ANY archetype (implement, refactor, or predict)
[inspect]
script = """
import inspect_kit
inspect_kit.emit("bytecode", inspect_kit.bytecode("t[2] += [50, 60]"))
"""
```

---

### 5.3 Reusable PDF Discovery & Font-Aware Extraction (`packgen extract`)

#### Step A: Book Folder Discovery (`packgen/discovery.py`)
1. Scans `<pdf_dir>` for `*.pdf` (non-recursive).
2. Optional `<pdf_dir>/book-source.toml` lets any textbook override book ID/title, profile, chapter glob/order, or skip patterns.
3. Automatic filename + PDF `/Title` metadata matching:
   - **O'Reilly/Web-Print style:** `^(?P<num>\d+)\.\s+(?P<title>.+?)\s+_\s+(?P<book>.+)\.pdf$` (reads PDF `/Title` via PyMuPDF to recover punctuation like `:` and `|`).
   - **Standard numbered style:** `^(?:ch(?:apter)?[\s._-]*)?(?P<num>\d+)[\s._-]+(?P<title>.+)\.pdf$`
4. Auto-skips non-chapter files matching `^(index|preface|foreword|colophon|cover|appendix|toc|table of contents)\b` (case-insensitive) and prints them clearly in `packgen scan`.
5. Numeric chapter sort (`1, 2, ..., 10`).

#### Step B: Font-Aware Extraction & Normalization (`packgen/extractor.py`)
1. Uses `pymupdf` (`fitz`) span-level metadata (`font`, `size`, `flags`, `bbox`) across all pages:
   - Computes character-weighted modal body font size to detect headings reliably across publishers.
   - Identifies monospace spans via PyMuPDF monospace flag (`flags & 8`) plus font-name heuristics (`Mono`, `Courier`, `Consolas`, `Inconsolata`, `Menlo`, `Code`).
   - Detects and strips repeated running headers/footers (short spans at identical top/bottom y-bands on `>= 30%` of pages).
2. **Deterministic De-Hyphenation:** Strips Unicode `U+2010` (`‐`) and soft hyphen `U+00AD` immediately before newlines in prose (`fea‐\ntures` → `features`), preserving ASCII `-` (`f-string`, `dunder-getitem`) and leaving code blocks untouched.
3. **Cross-Page Code & Doctest Stitching:** Groups consecutive monospace lines into `code` / `doctest` blocks, reconstructs relative indentation from span `x0` coordinates, and seamlessly stitches code blocks split across page breaks (`\x0c`).
4. **Sidebar / Callout Detection:** Classifies shaded/bordered callouts or ALL-CAPS short sidebar headers (e.g., `MAGIC AND DUNDER`, `ELLIPSIS IN DOCTESTS`) as `sidebar` blocks attached to their parent section.
5. **Output:** Emits typed **Chapter IR** to `.work/<book-id>/ir/chXX-<slug>.json` (ordered `Section`s with `id`, `heading`, `level`, `page_range`, and typed `blocks`) plus readable `.work/<book-id>/ir/chXX-<slug>.md` with `<!-- section: S03 | pages: 4-7 -->` markers.

---

### 5.4 Book Profiles & Pluggable Verifiers (`packgen/profiles/`)

- **`BookProfile`** (loaded from built-in `packgen/profiles/*.toml` or `--profile path/to/custom.toml`):
  - `id`, `language`, `verifier` (`"python"`), `target_drills_per_chapter` (`min=6, max=9`), `archetype_mix` (`implement=3, refactor=2, predict=2`), `system_rubric` (pedagogical rubric + paraphrasing/originality rules), `inspector_kinds` (`["bytecode", "memory", "unicode"]`).
  - Built-in profiles: `fluent-python` and `generic-python`.
- **`Verifier` Protocol:**
  - `verify_drill(drill: DrillSpec, mode: Literal["solution", "starter", "predict"], runtime_bin: str, timeout_s: float) -> HarnessResult`
  - `verify_snippet(code: str, requires: list[str], expect_error: str | None, runtime_bin: str, timeout_s: float) -> HarnessResult`
  - Milestone 1 implements `PythonVerifier` invoking `harness/runner.py`. Future languages implement a new `Verifier` + `BookProfile` without changing discovery, extraction, blueprint, generation, or repair orchestration.

---

### 5.5 Two-Pass Generation & Targeted Auto-Repair (`packgen/generator.py` & `providers/`)

#### Direct Cloud LLM Provider Adapters (`packgen/providers/`)
- **`LLMProvider` protocol:** `generate_structured(system_prompt: str, user_prompt: str, response_model: type[T]) -> T` with exponential backoff on HTTP 429/5xx and token usage reporting.
- **`GeminiProvider` (`google-genai`, primary default):** Uses structured JSON schema output (`response_mime_type="application/json"`, `response_schema=response_model`); reads `GEMINI_API_KEY`; default `--model gemini-2.5-pro`.
- **`OpenAICompatProvider` (`openai` SDK):** Uses structured JSON outputs with configurable `--model`, `--base-url`, and `--api-key-env` (defaults `OPENAI_API_KEY`); works with OpenAI, OpenRouter, and local Ollama endpoints.

#### Pass 1 — Whole-Chapter Blueprint & Lesson
- **Input:** Full Chapter IR Markdown (large-context cloud model handles up to ~80-page chapters like Ch 2 in one pass) + `BookProfile.system_rubric` + active Python version + prior chapter concept tags.
- **Structured Output (`ChapterBlueprint`):**
  - `concepts`: Ordered `{ tag, title, prerequisites }`.
  - `lesson_md`: Concise, paraphrased concept notes with self-contained ```` ```python runnable id="..." ```` blocks.
  - `drill_plans`: 6–9 balanced drills (`implement`, `refactor`, `predict`) mapping each drill to `slug`, `title`, `concept_tag`, `archetype`, `difficulty`, `section_ids`, `learning_objective`, `ast_rule_intent`, `inspector_kind`, and `optional_packages`.
- **Caching & Checkpoint:** Saved to `.work/<book-id>/blueprints/chXX-<slug>.json`. `--blueprint-only` stops here for human/agent review.
- **Lesson Snippet Verification & Repair:** Every runnable fence in `lesson.md` is verified via `harness/runner.py --mode snippet`; failing snippets undergo bounded targeted repair (up to `--max-retries`).

#### Pass 2 — Per-Drill Synthesis & Bounded Auto-Repair
For each item in `drill_plans` (skippable when `--resume` finds an already-verified drill on disk):
1. **Focused Context Assembly:** Pulls only the IR sections listed in `section_ids` + concept summary + `BookProfile` drill rules + `inspect_kit` API reference + active Python version.
2. **Synthesis:** Calls `provider.generate_structured(..., DrillSpec)`.
3. **Deterministic Verification Gate (via `PythonVerifier` → `harness/runner.py`):**
   - **Check 1 (Schema):** Valid `DrillSpec` with archetype-consistent tables (`[code]` for `implement`/`refactor`; `[predict]` for `predict`).
   - **Check 2 (Solution / Predict Verification):**
     - `implement` / `refactor`: `harness/runner.py --mode drill` with `solution_code` MUST pass all tests, all `ast_rules`, and `[inspect].script` (if present).
     - `predict`: `harness/runner.py --mode predict` (validation mode, no `--answer`) executes `[predict].snippet` and verifies it reproduces `expected_output` (for `exact_output`) or raises `expected_exception` (for `exception` or when set on `choice`), AND executes `[inspect].script` verifying at least one non-empty inspector panel is emitted.
   - **Check 3 (Starter Must Fail — `implement` / `refactor` only):** Runs `harness/runner.py --mode drill` with `starter_code`; MUST return `passed == False` (failing tests or violating `ast_rules`).
   - **Check 4 (Optional Package Policy):** If `optional_packages` is absent in the target Python environment, `packgen generate` warns loudly and **quarantines** the drill by default (preventing unverified drills from shipping into `curriculum/`) unless `--allow-unverified-optional` is explicitly passed. Installing `uv sync --extra book-fluent` (`numpy`, `pyuca`) allows full runtime verification of all Ch 1–4 drills.
4. **Targeted Repair Loop:** On any failure, sends ONLY that drill's current `DrillSpec` + the exact harness diagnostics back to the LLM for up to `--max-retries` (default `3`).
5. **Quarantine Guarantee:** Drills still failing after `--max-retries` go to `.work/<book-id>/failed/chXX-<slug>/NN-<slug>.toml` + `.diagnostics.json` and are omitted from `curriculum/` and `chapter.toml`.

---

### 5.6 Shared Deterministic Harness (`harness/runner.py`) — Locked CLI & JSON Contract

Invoked identically by `packgen validate` and Milestone 2's Tauri Rust backend across four modes:

```bash
# 1. Implement / Refactor drill grading (runs AST rules, tests, and optional [inspect].script)
python3 harness/runner.py --mode drill --drill path/to/drill.toml --submission path/to/sub.py [--timeout 5]

# 2. Predict drill grading (user answer) OR validation (omit --answer to verify snippet + inspect_script)
python3 harness/runner.py --mode predict --drill path/to/drill.toml [--answer "1"] [--timeout 5]

# 3. Standalone inspector execution (runs [inspect].script; optional --submission injects `submission` module)
python3 harness/runner.py --mode inspect --drill path/to/drill.toml [--submission path/to/sub.py] [--timeout 5]

# 4. Inline lesson.md snippet execution
python3 harness/runner.py --mode snippet --submission path/to/snippet.py [--requires numpy,pyuca] [--expect-error TypeError] [--timeout 5]
```
*(All drill modes also accept `--drill-json <path.json>` in place of `--drill <path.toml>` for Python 3.10 zero-dep compatibility.)*

#### Structured JSON Output Contract (`stdout`)
```json
{
  "schema_version": 1,
  "mode": "drill",
  "passed": true,
  "python_version": "3.14.7",
  "duration_ms": 42,
  "missing_optional_packages": [],
  "ast_check": {
    "passed": true,
    "violations": []
  },
  "test_results": {
    "passed": true,
    "total": 5,
    "failures": []
  },
  "predict_result": null,
  "inspect_panels": {
    "bytecode": null,
    "memory": null,
    "unicode": null
  },
  "stdout": "",
  "stderr": "",
  "error": null
}
```
- When `mode == "predict"`, `predict_result` contains `{ "answer_mode": "...", "user_answer": "...", "expected": "...", "actual_output": "...", "actual_exception": "...", "correct": true }`.

#### Core Harness Modules
1. **`harness/ast_checker.py`:** Evaluates `require_nodes`, `forbid_nodes`, `require_calls`, `forbid_calls`, `require_operators`, `forbid_operators`, and `require_keyword_args` (`{ call, kwarg }`) via Python's `ast` module, emitting line-numbered diagnostics.
2. **`harness/test_exec.py`:** Runs inside a fresh `tempfile.TemporaryDirectory()`. Checks `optional_packages` via `importlib.util.find_spec`. Loads `submission.py` as an isolated `types.ModuleType("submission")`. Executes doctest blocks (`doctest.DocTestParser` + `ELLIPSIS | NORMALIZE_WHITESPACE`) and/or `test_*()` / assertion blocks against the submission namespace, capturing structured diffs and tracebacks.
3. **`harness/inspect_kit.py`:** Injected as `inspect_kit` into `[inspect].script` execution.
   - **Runtime context:** When running alongside `--submission` (in `drill` or `inspect` mode), `submission` (the loaded submission module) is injected into `[inspect].script`'s globals alongside `inspect_kit`. In `predict` mode, `[inspect].script` runs standalone with `inspect_kit` (and access to any names defined in `[predict].snippet` if executed cleanly).
   - `inspect_kit.bytecode(target)` → Dynamic `dis.get_instructions(target)` returning `{ python_version, instructions: [{ offset, opname, arg, argrepr, starts_line, is_jump_target }] }`.
   - `inspect_kit.memory(items: dict[str, Any])` → `{ name, type, id_hex, size_bytes, mutable, repr, shared_with }`.
   - `inspect_kit.unicode(text: str, encodings=("utf-8", "cp1252", "utf-16le"))` → `{ text, code_points: [...], encodings: { enc: { hex, byte_count, error } } }`.
   - `inspect_kit.emit(panel_name, payload)` → Registers structured data into `inspect_panels`.

---

### 5.7 CLI Interface (`packgen`)

Run via `uv run packgen <command>`:

| Command | Offline? | Purpose |
| :--- | :---: | :--- |
| `packgen scan <pdf_dir>` | Yes | Lists discovered chapters (number, title, filename, pages), skipped files, and detected book metadata. |
| `packgen extract <pdf_dir> [--chapters 1-4] [--out .work/<book>]` | Yes | Font-aware PyMuPDF extraction → `.work/<book>/ir/chXX.{json,md}` + `manifest.json`. |
| `packgen generate <pdf_dir> [--chapters 1-4] [--profile fluent-python] [--provider gemini\|openai] [--model ...] [--base-url ...] [--blueprint-only] [--resume] [--max-retries 3] [--allow-unverified-optional] [--out curriculum/<book>]` | Cloud API | Runs `extract` (if missing) → Pass 1 Blueprint + `lesson.md` → Pass 2 Per-Drill Synthesis + Harness Verify/Repair Loop → writes verified pack. |
| `packgen validate <pack_dir> [--chapters 1-4] [--python /path/to/python3] [--timeout 5] [--strict-optional]` | Yes | Executes `harness/runner.py` across every chapter's runnable lesson snippets and drills (`solution` passes, `starter` fails, `predict` & `inspect` pass). Exits `0` with warnings on missing optional packages unless `--strict-optional` is passed. |

---

### 5.8 Milestone 2 Integration Roadmap (Desktop Trainer — High-Level)

Once Milestone 1 delivers `packgen`, `harness/runner.py`, and the live-verified *Fluent Python* Ch 1–4 packs, Milestone 2 builds the Tauri desktop app against these exact locked contracts:
1. **Rust Pack Loader:** Deserializes `book.toml`, `chapter.toml`, `lesson.md`, and `drills/*.toml` directly.
2. **Rust Subprocess Runner:** Invokes `harness/runner.py` in `--mode drill | predict | inspect | snippet` with a 5s timeout and renders JSON outputs directly (test diffs, AST diagnostics, predict explanations, Bytecode / Memory / Unicode inspector tabs).
3. **SQLite Mastery Engine:** Tracks `drill_attempts` and SM-2 `concept_mastery` keyed by `concept_tag`.
4. **React + CodeMirror 6 Studio:** Split-pane chapter reader (inline "Run" buttons on `python runnable` fences) + Vim-enabled CodeMirror 6 drill editor + review queue.

---

### 5.9 Engineering Calls Made & Items Left to the Implementation Plan

**Engineering calls made (review & correct any of these):**
1. **Open-source git hygiene:** Gitignore `*.pdf`, `.work/`, and `curriculum/` from commit zero; ship a small original `examples/sample-python-pack/` committed for CI and user onboarding; leave existing PDFs in the workspace root untouched.
2. **Unified `predict` & `[inspect]` schema:** Moved `inspect_script` to a top-level optional `[inspect]` table usable by all archetypes; put read-only `predict` code in `[predict].snippet` (omitting `[code]` on `predict` drills); added `--mode predict` to `harness/runner.py` so Rust never duplicates Python answer-grading logic; inject `submission` into `[inspect].script` globals when `--submission` is provided.
3. **Locked `lesson.md` fence grammar:** Standardized on ```` ```python runnable id="..." [requires="..."] [expect_error="..."] ```` executed via `harness/runner.py --mode snippet --submission <tmp.py>`.
4. **Optional packages policy:** Added `book-fluent = ["numpy", "pyuca"]` optional dependency group in `pyproject.toml` so Ch 1–4 drills are truly runtime-verified; `packgen generate` quarantines missing-optional drills by default unless `--allow-unverified-optional` is set; `packgen validate` warns and exits `0` by default unless `--strict-optional` is passed.
5. **Zero-dep harness Python 3.10+ compat:** Use stdlib `tomllib` on Python `>= 3.11` plus `--drill-json` fallback for Python `3.10`.
6. **Starter-must-fail sanity gate:** `implement`/`refactor` drills must fail when `starter_code` is run so no pre-solved drills slip through.

**Left to the implementation plan / builder:**
- Exact Pass 1 (Blueprint), Pass 2 (Drill Synthesis), and Repair prompt templates.
- Unit test fixtures (synthetic PDFs, golden IR snapshots, mock `LLMProvider`) plus live Ch 1–4 verification steps.
- `rich` CLI table formatting and verbosity flags.
