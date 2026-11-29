"""Data model shared by every stage of the pipeline.

The label taxonomy and the 1-3 severity scale are Project Sidewalk's, so AERA
labels can be compared with, or contributed to, that dataset without mapping.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field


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


def vote_confidence(agree: int, unsure: int, n_experts: int) -> float:
    """Confidence in a finding from the votes behind it, between 0 and 1.

    This is Laplace's rule of succession, ``(agree + 1) / (n + 2)``, with an
    "unsure" vote counted as half an agreement. It rises with the share of experts
    agreeing and with how many experts looked: one expert alone gives 0.67, two of
    two 0.75, three of three 0.80, two of three 0.60. A finding is therefore never
    certain, and a thin council is never mistaken for a unanimous full one.
    """
    if n_experts <= 0:
        return 0.0
    return round((agree + 0.5 * unsure + 1) / (n_experts + 2), 3)


def confidence_level(confidence: float) -> Confidence:
    """Bands for display: high from 0.75, medium from 0.60, otherwise low."""
    if confidence >= 0.75:
        return "high"
    return "medium" if confidence >= 0.6 else "low"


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

    def confidence(self, n_experts: int) -> float:
        return vote_confidence(len(self.agree), len(self.unsure), n_experts)


class Label(BaseModel):
    """A council-approved finding, as stored in the Labeled DB."""

    id: str
    candidate_id: int | None = None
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

    @computed_field
    @property
    def confidence(self) -> float:
        return vote_confidence(self.agree_count, self.unsure_count, self.n_experts)

    @computed_field
    @property
    def confidence_level(self) -> Confidence:
        return confidence_level(self.confidence)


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

    def frame_labels(self) -> dict[str, Any]:
        """Everything the council concluded about this frame, as one JSON-ready record.

        A frame can carry any number of labels. Each has its own confidence, so a
        reader picks a threshold instead of relying on the accept/reject cut.
        Candidates the council turned down are listed too, marked ``rejected``.
        """
        n = self.n_experts
        accepted = {label.candidate_id: label for label in self.labels}
        decisions = {}
        if self.moderator_report:
            decisions = {d.candidate_id: d for d in self.moderator_report.decisions}
        labels = []
        for candidate in self.candidates:
            label = accepted.get(candidate.id)
            decision = decisions.get(candidate.id)
            confidence = candidate.confidence(n)
            labels.append(
                {
                    "label_id": label.id if label else None,
                    "status": "accepted" if label else "rejected",
                    "label_type": label.label_type if label else candidate.label_type,
                    "severity": label.severity if label else candidate.severity,
                    "confidence": confidence,
                    "confidence_level": confidence_level(confidence),
                    "votes": {
                        "agree": len(candidate.agree),
                        "disagree": len(candidate.disagree),
                        "unsure": len(candidate.unsure),
                        "experts": n,
                    },
                    "box": [round(v, 4) for v in candidate.box],
                    "description": label.description
                    if label
                    else candidate.descriptions[candidate.proposed_by[0]],
                    "tags": candidate.tags,
                    "decided_by": "moderator" if decision else "majority vote",
                    "rationale": decision.rationale if decision else "",
                }
            )
        labels.sort(key=lambda item: (item["status"] != "accepted", -item["confidence"]))
        return {
            "capture_id": self.capture_id,
            "session_id": self.session_id,
            "experts_on_council": len(self.experts),
            "experts_reporting": n,
            "experts_missing": [o.expert for o in self.opinions if o.report is None],
            "labels": labels,
        }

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
