"""Data model shared by every stage of the pipeline.

The label taxonomy and the 1-3 severity scale are Project Sidewalk's, so AERA
labels can be compared with, or contributed to, that dataset without mapping.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class LabelType(str, Enum):
    """Project Sidewalk label types."""

    CURB_RAMP = "CurbRamp"
    NO_CURB_RAMP = "NoCurbRamp"
    CROSSWALK = "Crosswalk"
    SURFACE_PROBLEM = "SurfaceProblem"
    OBSTACLE = "Obstacle"
    SIGNAL = "Signal"
    NO_SIDEWALK = "NoSidewalk"
    OTHER = "Other"

    @property
    def is_feature(self) -> bool:
        """Features are rated for quality; everything else is rated for severity."""
        return self in _FEATURES


_FEATURES = {LabelType.CURB_RAMP, LabelType.CROSSWALK, LabelType.SIGNAL}

LabelTypeName = Literal[
    "CurbRamp",
    "NoCurbRamp",
    "Crosswalk",
    "SurfaceProblem",
    "Obstacle",
    "Signal",
    "NoSidewalk",
    "Other",
]
Severity = Literal[1, 2, 3]
Confidence = Literal["high", "medium", "low"]
Stance = Literal["agree", "disagree", "unsure"]

#: A box is ``[left, top, right, bottom]`` as fractions (0-1) of image width and height.
Box = list[float]


# --------------------------------------------------------------------------- capture


class GpsFix(BaseModel):
    lat: float
    lon: float
    accuracy_m: float | None = None
    heading_deg: float | None = None
    source: str = "unknown"


class Capture(BaseModel):
    """One stored frame in the Raw DB."""

    id: str
    session_id: str
    captured_at: datetime
    image_path: str = Field(description="Path relative to the data directory.")
    sha256: str
    width: int
    height: int
    gps: GpsFix | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- council


class Observation(BaseModel):
    """One thing an expert reports in a frame."""

    label_type: LabelTypeName
    severity: Severity = Field(
        description="Problems: 1 low, 2 medium, 3 high. Features (CurbRamp, Crosswalk, "
        "Signal): 1 good quality, 2 okay, 3 low quality."
    )
    box: Box = Field(
        description="[left, top, right, bottom] as fractions of image width and height, "
        "0 to 1. Box the item itself snugly."
    )
    description: str = Field(
        description="What is visible and why it matters to a wheelchair, walker, stroller "
        "or cane user."
    )
    tags: list[str] = Field(
        description="Short lower-case qualifiers, e.g. 'height difference', 'cracks', "
        "'narrow', 'no tactile warning'. Empty if none apply."
    )
    confidence: Confidence


class ExpertReport(BaseModel):
    """An expert's independent, first-round reading of a frame."""

    usable: bool = Field(
        description="False if the walking surface is out of frame or too blurred or dark to judge."
    )
    scene: str = Field(description="One short clause naming what the camera is looking at.")
    observations: list[Observation]


class Vote(BaseModel):
    candidate_id: int
    stance: Stance
    severity: Severity = Field(description="Your own rating if you agree; else repeat theirs.")
    comment: str = Field(description="One sentence giving the visual evidence for your stance.")


class Ballot(BaseModel):
    """An expert's second-round votes on findings it did not report itself."""

    votes: list[Vote]


class ModeratorDecision(BaseModel):
    candidate_id: int
    accept: bool
    label_type: LabelTypeName
    severity: Severity
    description: str = Field(description="Final wording of the finding, one or two sentences.")
    rationale: str = Field(description="Why the council's evidence supports this decision.")


class ModeratorReport(BaseModel):
    decisions: list[ModeratorDecision]
    summary: str = Field(description="One sentence on the frame as a whole.")


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class Opinion(BaseModel):
    """A stored expert report, or the reason there is none."""

    expert: str
    model: str
    report: ExpertReport | None = None
    error: str | None = None
    usage: Usage = Field(default_factory=Usage)


class CastBallot(BaseModel):
    expert: str
    model: str
    ballot: Ballot | None = None
    error: str | None = None
    usage: Usage = Field(default_factory=Usage)


class Candidate(BaseModel):
    """A finding proposed by one or more experts, with the council's tally."""

    id: int
    label_type: LabelTypeName
    severity: Severity
    box: Box
    descriptions: dict[str, str] = Field(description="Expert name -> its description.")
    tags: list[str] = Field(default_factory=list)
    proposed_by: list[str]
    agree: list[str] = Field(default_factory=list)
    disagree: list[str] = Field(default_factory=list)
    unsure: list[str] = Field(default_factory=list)
    comments: dict[str, str] = Field(default_factory=dict)

    def agreement(self, n_experts: int) -> float:
        return len(self.agree) / n_experts if n_experts else 0.0


class Label(BaseModel):
    """A council-approved finding, as stored in the Labeled DB."""

    id: str
    capture_id: str
    session_id: str
    label_type: LabelTypeName
    severity: Severity
    box: Box
    description: str
    tags: list[str] = Field(default_factory=list)
    lat: float | None = None
    lon: float | None = None
    captured_at: datetime
    agree_count: int
    disagree_count: int
    unsure_count: int
    n_experts: int
    agreement: float
    rationale: str = ""
    created_at: datetime


class Verdict(BaseModel):
    """The full council transcript for one frame: who said what, and what was decided."""

    capture_id: str
    session_id: str
    experts: list[str]
    moderator: str | None
    opinions: list[Opinion]
    ballots: list[CastBallot] = Field(default_factory=list)
    candidates: list[Candidate] = Field(default_factory=list)
    moderator_report: ModeratorReport | None = None
    moderator_error: str | None = None
    moderator_usage: Usage = Field(default_factory=Usage)
    labels: list[Label] = Field(default_factory=list)
    overrides: list[int] = Field(
        default_factory=list,
        description="Candidate ids where the moderator went against the majority vote.",
    )

    @property
    def n_experts(self) -> int:
        """Experts that returned a report (abstentions and failures are not counted)."""
        return sum(1 for o in self.opinions if o.report is not None)

    def usage_by_model(self) -> dict[str, Usage]:
        totals: dict[str, Usage] = {}

        def add(model: str, usage: Usage) -> None:
            total = totals.setdefault(model, Usage())
            total.input_tokens += usage.input_tokens
            total.output_tokens += usage.output_tokens

        for opinion in self.opinions:
            add(opinion.model, opinion.usage)
        for cast in self.ballots:
            add(cast.model, cast.usage)
        if self.moderator:
            add(self.moderator, self.moderator_usage)
        return totals
