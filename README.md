# packgen-booklab

Turn technical textbook chapter PDFs that you own into **verified, portable active-recall curriculum packs**—complete with concise lesson notes, runnable code examples, implementation & AST-checked refactoring drills, predict-and-inspect runtime puzzlers, and a **zero-dependency execution harness**.

`packgen-booklab` ships two decoupled components that share a single locked pack and execution contract:

1. **`packgen` (Hybrid CLI):** Deterministic, offline PDF discovery, font-aware extraction, and strict harness validation—paired with an optional two-pass cloud/local LLM generator (`Gemini`, `OpenAI`, `OpenRouter`, or `Ollama`) featuring a bounded verify-and-repair loop.
2. **`harness/runner.py` (Zero-Dependency Execution Engine):** A stdlib-only Python runner (`>= 3.10`) that executes drills, AST rules, doctests/assertions, predict puzzles, inline lesson snippets, and dynamic CPython internals inspectors (`dis` bytecode, memory/object aliasing, Unicode code points & byte encodings) inside isolated temporary directories with hard timeouts.

> **Copyright & Open-Source Hygiene:** This repository ships **no** copyrighted textbooks, extracted chapter text, or book-derived curriculum packs. `*.pdf`, `.work/`, `curriculum/`, and `.env*` are gitignored by default. Bring your own legitimately owned PDFs locally, or try the included original sample pack under `examples/sample-python-pack/`.

---

## Pipeline Overview

```text
<book-pdfs>/                       ──▶  packgen scan / extract   ──▶  .work/<book>/ir/chXX.{json,md}
  1. Chapter One _ Book.pdf                                            (font-aware IR, de-hyphenated,
  2. Chapter Two _ Book.pdf                                             cross-page code stitched)
  Index _ Book.pdf (auto-skipped)  ──▶  packgen generate         ──▶  curriculum/<book>/
                                        Pass 1: Blueprint + lesson      book.toml
                                        Pass 2: Per-drill + repair      chapters/chXX-*/
                                   ──▶  packgen validate                 ├── chapter.toml
                                        (shared harness/runner.py)       ├── lesson.md
                                                                         └── drills/*.toml
```

## Key Features

- **Hybrid Workflow (`extract` + `validate` 100% offline):** Inspect or hand-edit extracted chapter IR (`.work/<book>/ir/`) and chapter blueprints (`.work/<book>/blueprints/`) directly—or let `packgen generate` synthesize and self-repair drills end-to-end.
- **Layout-Aware PDF Extraction (`PyMuPDF`):** Auto-detects headings, body text, sidebars, and monospace code/doctests; strips repeated running headers/footers before stitching multi-page code listings; deterministically removes Unicode `U+2010`/`U+00AD` prose line-wrap hyphens while preserving ASCII `-` and code indentation.
- **Zero Broken Drills Guarantee:** Every generated drill must pass schema validation, behavioral tests + AST rules (for `implement`/`refactor`), non-empty runtime inspection panels (when `[inspect]` is present), and a **starter-must-fail** gate so pre-solved drills never ship. Unrepairable drills are quarantined to `.work/<book>/failed/` with full diagnostics.
- **Python 3.14-Safe Internals Inspection:** `inspect_kit.bytecode()` uses `dis.get_instructions()` dynamically on the active interpreter rather than asserting CPython 3.10 opcode names; `inspect_kit.memory()` tracks `id()`, sizes, mutability, and shared references; `inspect_kit.unicode()` inspects code points, names, categories, and multi-encoding hex bytes.
- **Reusable Across Textbooks:** Swap built-in profiles (`fluent-python`, `generic-python`) or supply a custom `--profile path/to/profile.toml`. Outer pack metadata and the `Verifier` protocol are designed for future non-Python profiles.

---

## Quick Start

### Prerequisites
- Python `>= 3.11` for `packgen` (the standalone `harness/runner.py` supports Python `>= 3.10` with zero third-party packages)
- [`uv`](https://docs.astral.sh/uv/)

### 1. Install

```bash
git clone https://github.com/jt-synapse/packgen-booklab.git
cd packgen-booklab
uv sync --group dev

# Optional: install extras used by Fluent Python Ch 2 & Ch 4 drills (numpy, pyuca)
uv sync --group dev --extra book-fluent
```

### 2. Validate the Included Sample Pack (Offline)

```bash
uv run packgen validate examples/sample-python-pack --strict-optional
```

### 3. Scan & Extract Your Own Folder of Chapter PDFs (Offline)

Point `packgen` at any directory containing numbered chapter PDFs (e.g., `1. The Python Data Model _ Fluent Python, 2nd Edition.pdf` or `01-intro.pdf`):

```bash
uv run packgen scan /path/to/book-pdfs
uv run packgen extract /path/to/book-pdfs --chapters 1-4
```

### 4. Generate & Validate a Verified Curriculum Pack

```bash
# Using Gemini (default model: gemini-2.5-pro)
export GEMINI_API_KEY="your-key"
uv run packgen generate /path/to/book-pdfs --chapters 1-4 --profile fluent-python --provider gemini --resume

# Or using OpenAI / OpenRouter / local Ollama (via --base-url)
export OPENAI_API_KEY="your-key"
uv run packgen generate /path/to/book-pdfs --chapters 1-4 --profile fluent-python --provider openai --resume

# Or load keys from a gitignored .env.local file with uv
uv run --env-file .env.local packgen generate /path/to/book-pdfs --chapters 1-4 --profile fluent-python --provider openai --resume

# Validate the generated pack strictly offline
uv run packgen validate curriculum/<book-id> --strict-optional
```

Use `--blueprint-only` to stop after Pass 1 so you can review or customize `.work/<book-id>/blueprints/chXX-*.json` before generating drills, then re-run with `--resume`.

---

## Supported PDF Folder Layouts

`packgen scan` automatically recognizes:
- **Web-print / O'Reilly style:** `1. Chapter Title _ Book Title.pdf` (recovers punctuation like `:` and `|` from PDF `/Title` metadata)
- **Standard numbered style:** `01-chapter-title.pdf`, `Chapter 01 - Title.pdf`, `1_Title.pdf`
- **Auto-skipped non-chapters:** `Index`, `Preface`, `Foreword`, `Colophon`, `Cover`, `Appendix`, `TOC`

For unconventional folders, place an optional `book-source.toml` inside the PDF folder to override `id`, `title`, `chapter_glob`, `chapters`, or `skip_patterns`.

---

## Portable Curriculum Pack Schema (v1)

```text
curriculum/<book-id>/
├── book.toml
└── chapters/
    └── ch01-chapter-slug/
        ├── chapter.toml       # Ordered concept tags (with prerequisites) + verified drill list
        ├── lesson.md          # Concept notes + runnable fences:
        │                      #   ```python runnable id="ch01-ex01" [requires="numpy"] [expect_error="TypeError"]
        └── drills/
            ├── 01-*.toml      # archetype = "implement" ([code] + optional [ast_rules], [inspect])
            ├── 02-*.toml      # archetype = "refactor"  ([code] + [ast_rules] + optional [inspect])
            └── 03-*.toml      # archetype = "predict"   ([predict] + optional [inspect]; no [code])
```

See [examples/sample-python-pack/](examples/sample-python-pack/) for concrete v1 examples of every file and archetype, and [docs/specs/2026-11-28-packgen-design.md](docs/specs/2026-11-28-packgen-design.md) for the complete specification.

---

## Shared Harness CLI (`harness/runner.py`)

`harness/runner.py` uses Python's standard library only and emits a single 13-key JSON document on `stdout` across four modes:

```bash
# 1. Grade an implement/refactor drill
python3 harness/runner.py --mode drill --drill path/to/drill.toml --submission path/to/sub.py --timeout 5

# 2. Validate or grade a predict drill (omit --answer to verify snippet + inspect script)
python3 harness/runner.py --mode predict --drill path/to/drill.toml --answer "1"

# 3. Run a drill's [inspect].script standalone (optional --submission injects `submission`)
python3 harness/runner.py --mode inspect --drill path/to/drill.toml --submission path/to/sub.py

# 4. Run an inline lesson.md snippet
python3 harness/runner.py --mode snippet --submission path/to/snippet.py --requires numpy --expect-error TypeError
```

Pass `--drill-json <path.json>` instead of `--drill <path.toml>` when running against Python 3.10 targets (where `tomllib` is not in the standard library).

---

## Extending to Other Textbooks & Languages

- **New Python textbook:** Copy [packgen/profiles/generic_python.toml](packgen/profiles/generic_python.toml), customize `target_drills_min`/`max`, `archetype_mix`, and `system_rubric`, and pass `--profile my-book.toml`.
- **New programming language:** Implement the `Verifier` protocol in [packgen/profiles/base.py](packgen/profiles/base.py) (`verify_drill`, `verify_snippet`) and pair it with a language-specific `BookProfile`. Discovery, extraction, blueprint planning, and repair orchestration require zero changes.

---

## Development

```bash
# Run full test suite (offline, 93 tests)
uv run pytest -v

# Lint with Ruff
uv run ruff check harness packgen tests
```

## Roadmap

- **Milestone 1 (Complete):** Reusable `packgen` Hybrid CLI, font-aware PyMuPDF extractor, Gemini & OpenAI-compatible structured adapters, two-pass generator with bounded repair & quarantine, zero-dependency `harness/runner.py`, and committed sample pack.
- **Milestone 2 (Planned):** Offline Desktop Interactive Trainer (Tauri + React + CodeMirror 6 with Vim mode + SQLite SM-2 spaced mastery tracking) consuming `curriculum/` packs and `harness/runner.py` directly.
