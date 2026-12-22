"""Contract between the client and the estimation service."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

OUT_OF_SCOPE_PREFIX = "Out of scope:"
LOW_CONFIDENCE_PCT = 30


class ProjectType(str, Enum):
    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"


class DetailLevel(str, Enum):
    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"


class OutputFormat(str, Enum):
    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"


class ReferenceProject(BaseModel):
    """A past project the caller considers similar."""

    name: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=500)
    hours: int = Field(ge=1)


class EstimationRequest(BaseModel):
    description: str = Field(min_length=20, max_length=2000)
    project_type: ProjectType
    detail_level: DetailLevel
    output_format: OutputFormat
    reference_projects: list[ReferenceProject] | None = Field(default=None, max_length=5)

    def user_texts(self) -> str:
        """Everything the caller typed, which is what the input guardrails must read."""
        references = [f"{r.name}: {r.description}" for r in self.reference_projects or []]
        return "\n".join([self.description, *references])


class Phase(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    hours: int = Field(ge=1, le=5000)
    duration_weeks: int = Field(ge=1, le=52)
    confidence_pct: int = Field(ge=0, le=100)
    assumptions: list[str] = Field(default_factory=list)


class EstimationResult(BaseModel):
    """What the model must return. When a rule below fails, Instructor sends the
    error back to the model and asks again.

    Field order matters: the model writes `phases` before the totals, so it adds up
    numbers it has already committed to instead of inventing a round total first.
    """

    summary: str = Field(min_length=10, max_length=3000)
    confidence_pct: int = Field(ge=0, le=100)
    phases: list[Phase] = Field(max_length=20)
    total_hours: int = Field(ge=0)
    total_duration_weeks: int = Field(ge=0, le=104)
    team: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)

    @property
    def out_of_scope(self) -> bool:
        return self.summary.startswith(OUT_OF_SCOPE_PREFIX)

    @model_validator(mode="after")
    def business_rules(self) -> "EstimationResult":
        if self.out_of_scope:
            if self.phases or self.total_hours or self.total_duration_weeks:
                raise ValueError("an out of scope answer must have no phases and totals of 0")
            return self
        if self.confidence_pct < LOW_CONFIDENCE_PCT:
            raise ValueError(
                f"confidence_pct below {LOW_CONFIDENCE_PCT} requires a summary that starts "
                f"with {OUT_OF_SCOPE_PREFIX!r}"
            )
        if not self.phases:
            raise ValueError("an estimate needs at least one phase")
        hours = sum(phase.hours for phase in self.phases)
        if hours != self.total_hours:
            raise ValueError(f"total_hours is {self.total_hours} but the sum of the phase hours is {hours}")
        weeks = [phase.duration_weeks for phase in self.phases]
        if not max(weeks) <= self.total_duration_weeks <= sum(weeks):
            raise ValueError(
                f"total_duration_weeks must be between {max(weeks)} (all phases in parallel) "
                f"and {sum(weeks)} (one after another)"
            )
        return self


class Verdict(BaseModel):
    """The LLM judge's opinion of an estimate."""

    coherent: bool
    problems: list[str] = Field(default_factory=list)


class EstimationResponse(BaseModel):
    result: EstimationResult
    prompt_version: str
    cached: bool = False
    cache_kind: Literal["exact", "semantic"] | None = None
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    warnings: list[str] = Field(default_factory=list)
