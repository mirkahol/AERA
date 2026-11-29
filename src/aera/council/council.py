"""The Moderated Expert Council.

For one frame the council runs up to three stages:

1. **Assess.** Every expert reports on the image independently and in parallel.
2. **Deliberate.** Reports are merged into candidate findings. Any candidate that
   not every expert reported goes back to the experts who missed it, who vote
   agree, disagree or unsure without seeing how many colleagues reported it.
3. **Moderate.** A moderator sees the image, the candidates and the votes, and
   decides which become labels. With no moderator, a majority vote decides.

Everything said at each stage is kept in the :class:`~aera.schema.Verdict`.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from aera.council.consensus import build_candidates, majority
from aera.council.experts import EncodedImage, Expert, Moderator
from aera.schema import (
    Candidate,
    Capture,
    CastBallot,
    Label,
    ModeratorDecision,
    Opinion,
    Verdict,
)


class Council:
    def __init__(
        self,
        experts: Sequence[Expert],
        moderator: Moderator | None = None,
        deliberate: bool = True,
        quorum: float = 0.5,
        iou_threshold: float = 0.2,
    ):
        if not experts:
            raise ValueError("a council needs at least one expert")
        names = [e.name for e in experts]
        if len(set(names)) != len(names):
            raise ValueError(f"expert names must be unique, got {names}")
        self.experts = list(experts)
        self.moderator = moderator
        self.deliberate = deliberate
        self.quorum = quorum
        self.iou_threshold = iou_threshold

    def review(self, capture: Capture, jpeg: bytes) -> Verdict:
        """Run the council on one frame and return the full transcript."""
        image = EncodedImage.from_jpeg(jpeg)
        verdict = Verdict(
            capture_id=capture.id,
            session_id=capture.session_id,
            experts=[e.name for e in self.experts],
            moderator=self.moderator.model if self.moderator else None,
            opinions=self._assess(image),
        )
        verdict.candidates = build_candidates(verdict.opinions, self.iou_threshold)
        if not verdict.candidates:
            return verdict

        if self.deliberate:
            verdict.ballots = self._deliberate(image, verdict)

        n_experts = verdict.n_experts
        decisions = None
        if self.moderator:
            try:
                report, usage = self.moderator.moderate(image, verdict.candidates, n_experts)
                verdict.moderator_report, verdict.moderator_usage = report, usage
                decisions = {d.candidate_id: d for d in report.decisions}
            except Exception as exc:  # the vote still stands if the chair fails
                verdict.moderator_error = f"{type(exc).__name__}: {exc}"

        for candidate in verdict.candidates:
            voted_in = majority(candidate, n_experts, self.quorum)
            decision = decisions.get(candidate.id) if decisions is not None else None
            accepted = decision.accept if decision else voted_in
            if decision and decision.accept != voted_in:
                verdict.overrides.append(candidate.id)
            if accepted:
                verdict.labels.append(_label(capture, candidate, n_experts, decision))
        return verdict

    def _assess(self, image: EncodedImage) -> list[Opinion]:
        def ask(expert: Expert) -> Opinion:
            try:
                report, usage = expert.assess(image)
                return Opinion(expert=expert.name, model=expert.model, report=report, usage=usage)
            except Exception as exc:
                return Opinion(
                    expert=expert.name, model=expert.model, error=f"{type(exc).__name__}: {exc}"
                )

        with ThreadPoolExecutor(max_workers=len(self.experts)) as pool:
            return list(pool.map(ask, self.experts))

    def _deliberate(self, image: EncodedImage, verdict: Verdict) -> list[CastBallot]:
        seated = {o.expert for o in verdict.opinions if o.report is not None}
        by_id = {c.id: c for c in verdict.candidates}

        def ask(expert: Expert) -> CastBallot | None:
            pending = [c for c in verdict.candidates if expert.name not in c.proposed_by]
            if expert.name not in seated or not pending:
                return None
            try:
                ballot, usage = expert.vote(image, pending)
                return CastBallot(
                    expert=expert.name, model=expert.model, ballot=ballot, usage=usage
                )
            except Exception as exc:
                return CastBallot(
                    expert=expert.name, model=expert.model, error=f"{type(exc).__name__}: {exc}"
                )

        with ThreadPoolExecutor(max_workers=len(self.experts)) as pool:
            cast = [b for b in pool.map(ask, self.experts) if b is not None]

        for entry in cast:
            pending = {c.id for c in verdict.candidates if entry.expert not in c.proposed_by}
            votes = {v.candidate_id: v for v in entry.ballot.votes} if entry.ballot else {}
            for candidate_id in pending:
                candidate = by_id[candidate_id]
                vote = votes.get(candidate_id)
                if vote is None:  # a failed or missing vote is recorded as unsure
                    candidate.unsure.append(entry.expert)
                    continue
                getattr(candidate, vote.stance).append(entry.expert)
                candidate.comments[entry.expert] = vote.comment
        return cast


def _label(
    capture: Capture, candidate: Candidate, n_experts: int, decision: ModeratorDecision | None
) -> Label:
    label_type = decision.label_type if decision else candidate.label_type
    severity = decision.severity if decision else candidate.severity
    description = (
        decision.description if decision else candidate.descriptions[candidate.proposed_by[0]]
    )
    return Label(
        id=uuid.uuid4().hex[:12],
        candidate_id=candidate.id,
        capture_id=capture.id,
        session_id=capture.session_id,
        label_type=label_type,
        severity=severity,
        box=candidate.box,
        description=description,
        tags=candidate.tags,
        lat=capture.gps.lat if capture.gps else None,
        lon=capture.gps.lon if capture.gps else None,
        captured_at=capture.captured_at,
        agree_count=len(candidate.agree),
        disagree_count=len(candidate.disagree),
        unsure_count=len(candidate.unsure),
        n_experts=n_experts,
        agreement=round(candidate.agreement(n_experts), 4),
        rationale=decision.rationale if decision else "Accepted by majority vote.",
        created_at=datetime.now(timezone.utc),
    )
