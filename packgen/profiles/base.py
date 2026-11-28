"""BookProfile model, Verifier protocol, and TOML profile loader."""

import tomllib
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, model_validator

from packgen.schemas import DrillSpec, HarnessResult

_PROFILES_DIR = Path(__file__).resolve().parent


class BookProfile(BaseModel):
    """Pedagogical and verifier configuration for a textbook or language family."""

    id: str
    language: str
    verifier: str
    target_drills_min: int = 6
    target_drills_max: int = 9
    archetype_mix: dict[str, int]
    system_rubric: str
    inspector_kinds: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_counts(self) -> "BookProfile":
        if self.target_drills_min < 1:
            raise ValueError("target_drills_min must be >= 1")
        if self.target_drills_max < self.target_drills_min:
            raise ValueError("target_drills_max must be >= target_drills_min")
        for archetype, count in self.archetype_mix.items():
            if count < 0:
                raise ValueError(f"archetype_mix[{archetype!r}] must be non-negative")
        return self


@runtime_checkable
class Verifier(Protocol):
    """Language-agnostic verification protocol implemented by concrete runtime verifiers."""

    def verify_drill(
        self,
        drill: DrillSpec,
        mode: Literal["solution", "starter", "predict"],
        runtime_bin: str,
        timeout_s: float,
    ) -> HarnessResult:
        """Verify a drill in solution, starter, or predict validation mode."""
        ...

    def verify_snippet(
        self,
        code: str,
        requires: list[str],
        expect_error: str | None,
        runtime_bin: str,
        timeout_s: float,
    ) -> HarnessResult:
        """Verify a standalone runnable lesson snippet."""
        ...


def load_profile(name_or_path: str) -> BookProfile:
    """Load a built-in profile by slug (e.g. 'fluent-python') or a custom TOML file path."""
    slug = name_or_path.strip().replace("-", "_")
    builtin_path = _PROFILES_DIR / f"{slug}.toml"
    if builtin_path.is_file():
        data = tomllib.loads(builtin_path.read_text(encoding="utf-8"))
        return BookProfile.model_validate(data)

    custom_path = Path(name_or_path)
    if custom_path.is_file():
        data = tomllib.loads(custom_path.read_text(encoding="utf-8"))
        return BookProfile.model_validate(data)

    raise FileNotFoundError(
        f"Profile {name_or_path!r} not found as built-in ({builtin_path}) or file path"
    )
