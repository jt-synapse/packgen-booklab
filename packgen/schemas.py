"""Locked v1 Pydantic schemas for packgen pipelines, packs, and harness results."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def _validate_schema_version_1(value: int) -> int:
    """Enforce the locked v1 schema version contract."""
    if value != 1:
        raise ValueError(f"Unsupported schema_version {value}; expected 1")
    return value


def _validate_difficulty(value: Any) -> int:
    """Enforce integer difficulty in {1, 2, 3} without JSON Schema enum/bounds."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in (1, 2, 3):
        raise ValueError(f"difficulty must be integer 1, 2, or 3; got {value!r}")
    return value


class DiscoveredChapter(BaseModel):
    """Metadata for a chapter PDF discovered in a book folder."""

    number: int
    title: str
    slug: str
    source_file: str
    page_count: int = 0


class BookManifest(BaseModel):
    """Manifest of discovered chapters and skipped files for a textbook source folder."""

    id: str
    title: str
    source_dir: str
    chapters: list[DiscoveredChapter]
    skipped_files: list[str] = Field(default_factory=list)


class IRBlock(BaseModel):
    """A single layout-classified content block extracted from a textbook page."""

    kind: Literal["heading", "paragraph", "code", "doctest", "sidebar", "list"]
    text: str
    page: int
    level: int | None = None


class IRSection(BaseModel):
    """A logical chapter section grouping ordered IR blocks and page bounds."""

    id: str
    heading: str
    level: int
    page_start: int
    page_end: int
    blocks: list[IRBlock] = Field(default_factory=list)


class ChapterIR(BaseModel):
    """Intermediate representation for an extracted textbook chapter."""

    chapter: DiscoveredChapter
    sections: list[IRSection] = Field(default_factory=list)


class RunnableSnippet(BaseModel):
    """A fenced runnable Python snippet extracted from a chapter's lesson.md."""

    id: str
    code: str
    requires: list[str] = Field(default_factory=list)
    expect_error: str | None = None


class ConceptSpec(BaseModel):
    """A concept tag and prerequisite dependency edge within a chapter."""

    tag: str
    title: str
    prerequisites: list[str] = Field(default_factory=list)


class BookMeta(BaseModel):
    """Top-level curriculum pack metadata stored in book.toml."""

    schema_version: int = 1
    id: str
    title: str
    language: str = "python"
    profile: str
    min_runtime_version: str = "3.10"
    optional_packages: list[str] = Field(default_factory=list)
    chapters: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: int) -> int:
        return _validate_schema_version_1(value)


class ChapterMeta(BaseModel):
    """Chapter-level metadata stored in chapter.toml."""

    schema_version: int = 1
    id: str
    number: int
    title: str
    slug: str
    source_file: str
    concepts: list[ConceptSpec] = Field(default_factory=list)
    drills: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: int) -> int:
        return _validate_schema_version_1(value)


class DrillPlanItem(BaseModel):
    """Pass 1 blueprint specification for a single drill to synthesize in Pass 2."""

    slug: str
    title: str
    concept_tag: str
    archetype: Literal["implement", "refactor", "predict"]
    difficulty: int
    section_ids: list[str]
    learning_objective: str
    ast_rule_intent: str = ""
    inspector_kind: Literal["none", "bytecode", "memory", "unicode"] = "none"
    optional_packages: list[str] = Field(default_factory=list)

    @field_validator("difficulty", mode="before")
    @classmethod
    def _check_difficulty(cls, value: Any) -> int:
        return _validate_difficulty(value)


class ChapterBlueprint(BaseModel):
    """Pass 1 structured output containing chapter concepts, lesson notes, and drill plans."""

    chapter_id: str
    concepts: list[ConceptSpec]
    lesson_md: str
    drill_plans: list[DrillPlanItem]


class KeywordArgRule(BaseModel):
    """Declarative AST requirement for a keyword argument on a target function call."""

    call: str
    kwarg: str


class AstRules(BaseModel):
    """Declarative AST rules evaluated by harness/ast_checker.py."""

    require_nodes: list[str] = Field(default_factory=list)
    forbid_nodes: list[str] = Field(default_factory=list)
    require_calls: list[str] = Field(default_factory=list)
    forbid_calls: list[str] = Field(default_factory=list)
    require_operators: list[str] = Field(default_factory=list)
    forbid_operators: list[str] = Field(default_factory=list)
    require_keyword_args: list[KeywordArgRule] = Field(default_factory=list)


class DrillMeta(BaseModel):
    """Drill metadata stored under [meta] in a drill TOML file."""

    id: str
    title: str
    concept_tag: str
    archetype: Literal["implement", "refactor", "predict"]
    difficulty: int
    book_section: str
    optional_packages: list[str] = Field(default_factory=list)

    @field_validator("difficulty", mode="before")
    @classmethod
    def _check_difficulty(cls, value: Any) -> int:
        return _validate_difficulty(value)


class DrillPrompt(BaseModel):
    """Learner-facing prompt statement and progressive hints under [prompt]."""

    statement: str
    hints: list[str] = Field(default_factory=list)


class DrillCode(BaseModel):
    """Starter, reference solution, and test suite under [code]."""

    starter_code: str
    solution_code: str
    test_code: str


class PredictSpec(BaseModel):
    """Prediction exercise specification under [predict]."""

    snippet: str
    question: str
    answer_mode: Literal["choice", "exact_output", "exception"]
    choices: list[str] = Field(default_factory=list)
    correct_choice: int | None = None
    expected_output: str | None = None
    expected_exception: str | None = None
    explanation: str

    @model_validator(mode="after")
    def _validate_answer_mode_fields(self) -> "PredictSpec":
        if self.answer_mode == "choice":
            if not self.choices:
                raise ValueError("predict.choices must be non-empty when answer_mode == 'choice'")
            if self.correct_choice is None or not (0 <= self.correct_choice < len(self.choices)):
                raise ValueError(
                    "predict.correct_choice must be a valid 0-based index into predict.choices"
                )
        elif self.answer_mode == "exact_output" and self.expected_output is None:
            raise ValueError(
                "predict.expected_output is required when answer_mode == 'exact_output'"
            )
        elif self.answer_mode == "exception" and (
            not self.expected_exception or not self.expected_exception.strip()
        ):
            raise ValueError(
                "predict.expected_exception must be non-empty when answer_mode == 'exception'"
            )
        return self


class InspectSpec(BaseModel):
    """Runtime inspection script configuration under [inspect]."""

    script: str

    @field_validator("script")
    @classmethod
    def _validate_non_empty_script(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("inspect.script must be non-empty")
        return value


class DrillSpec(BaseModel):
    """Complete locked v1 specification for a curriculum drill."""

    schema_version: int = 1
    meta: DrillMeta
    prompt: DrillPrompt
    code: DrillCode | None = None
    ast_rules: AstRules | None = None
    predict: PredictSpec | None = None
    inspect: InspectSpec | None = None

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: int) -> int:
        return _validate_schema_version_1(value)

    @model_validator(mode="after")
    def _enforce_archetype_table_invariants(self) -> "DrillSpec":
        archetype = self.meta.archetype
        if archetype in ("implement", "refactor"):
            if self.code is None:
                raise ValueError(f"[code] is required for archetype {archetype!r}")
            if self.predict is not None:
                raise ValueError(f"[predict] is forbidden for archetype {archetype!r}")
        elif archetype == "predict":
            if self.predict is None:
                raise ValueError("[predict] is required for archetype 'predict'")
            if self.code is not None:
                raise ValueError("[code] is forbidden for archetype 'predict'")
            if self.ast_rules is not None:
                raise ValueError("[ast_rules] is forbidden for archetype 'predict'")
        return self


class AstCheckResult(BaseModel):
    """AST rule check outcome emitted by harness/runner.py."""

    passed: bool
    violations: list[str] = Field(default_factory=list)


class TestFailure(BaseModel):
    """Single failing doctest or Python test case."""

    name: str
    error: str


class TestResults(BaseModel):
    """Aggregated doctest and unit test execution outcome."""

    passed: bool
    total: int
    failures: list[TestFailure] = Field(default_factory=list)


class PredictResult(BaseModel):
    """Prediction execution and grading outcome."""

    correct: bool
    actual_output: str = ""
    actual_stderr: str = ""
    actual_exception: str | None = None
    answer_mode: str
    user_answer: str | None = None
    expected: Any = None


class HarnessResult(BaseModel):
    """Locked 13-key JSON output contract emitted by harness/runner.py."""

    schema_version: int = 1
    mode: Literal["drill", "predict", "inspect", "snippet"]
    passed: bool
    python_version: str
    duration_ms: float
    missing_optional_packages: list[str] = Field(default_factory=list)
    ast_check: AstCheckResult | None = None
    test_results: TestResults | None = None
    predict_result: PredictResult | None = None
    inspect_panels: dict[str, Any] | None = None
    stdout: str = ""
    stderr: str = ""
    error: str | None = None

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: int) -> int:
        return _validate_schema_version_1(value)
