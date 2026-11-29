from __future__ import annotations

import pytest

from aera.capture import SyntheticSource
from aera.council import Council, ScriptedExpert, build_candidates, fleiss_kappa, iou
from aera.council.consensus import clean_box, median_severity
from aera.council.experts import describe_candidates
from aera.schema import ModeratorReport, Opinion, Usage
from conftest import report


def opinions(**reports):
    return [Opinion(expert=name, model=name, report=r) for name, r in reports.items()]


def test_iou():
    assert iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert iou([0, 0, 0.5, 0.5], [0.5, 0.5, 1, 1]) == 0.0
    assert iou([0, 0, 0.5, 1], [0.25, 0, 0.75, 1]) == pytest.approx(1 / 3)


def test_clean_box_orders_and_clamps():
    assert clean_box([0.8, 1.4, 0.2, -1]) == [0.2, 0.0, 0.8, 1.0]
    assert clean_box([0.1, 0.2]) == [0.0, 0.0, 1.0, 1.0]


def test_median_severity_breaks_ties_upward():
    assert median_severity([1, 3]) == 3
    assert median_severity([1, 2, 3]) == 2


def test_overlapping_reports_merge_into_one_candidate():
    candidates = build_candidates(
        opinions(
            a=report({"severity": 1}),
            b=report({"box": [0.45, 0.5, 0.65, 0.7], "severity": 3}),
            c=report(),
        )
    )
    assert len(candidates) == 1
    assert candidates[0].proposed_by == ["a", "b"]
    assert candidates[0].agree == ["a", "b"]
    assert candidates[0].severity == 3


def test_different_types_or_places_stay_separate():
    candidates = build_candidates(
        opinions(
            a=report({}, {"box": [0.0, 0.0, 0.1, 0.1]}),
            b=report({"label_type": "Obstacle"}),
        )
    )
    assert [c.label_type for c in candidates] == ["SurfaceProblem", "SurfaceProblem", "Obstacle"]


def test_one_expert_cannot_back_a_candidate_twice():
    candidates = build_candidates(opinions(a=report({}, {"box": [0.41, 0.5, 0.6, 0.7]})))
    assert len(candidates) == 2


def test_unusable_and_failed_reports_are_ignored():
    failed = Opinion(expert="b", model="b", error="boom")
    assert build_candidates([*opinions(a=report({}, usable=False)), failed]) == []


def test_voting_experts_do_not_see_the_tally():
    candidates = build_candidates(opinions(a=report({}), b=report({})))
    assert "votes" not in describe_candidates(candidates)
    assert '"agree": 2' in describe_candidates(candidates, n_experts=3)


def test_fleiss_kappa():
    assert fleiss_kappa([[3, 0], [0, 3]]) == pytest.approx(1.0)
    assert fleiss_kappa([[3, 0], [3, 0]]) is None  # no variation: undefined
    assert fleiss_kappa([]) is None
    assert fleiss_kappa([[2, 1], [1, 2], [3, 0], [0, 3]]) == pytest.approx(1 / 3)


def test_majority_vote_accepts_and_records_the_dissent(pipeline):
    session = pipeline.ingest(SyntheticSource(count=1))
    (verdict,) = pipeline.label(session)
    (label,) = verdict.labels
    assert (label.agree_count, label.disagree_count, label.n_experts) == (2, 1, 3)
    assert label.agreement == pytest.approx(2 / 3, abs=1e-3)
    assert [b.expert for b in verdict.ballots] == ["c"]  # only the expert who missed it votes
    assert label.lat is not None


def test_minority_finding_is_rejected_without_a_moderator(settings):
    council = Council(
        experts=[
            ScriptedExpert("a", report({})),
            ScriptedExpert("b", report(), stance="disagree"),
            ScriptedExpert("c", report(), stance="unsure"),
        ]
    )
    from aera.pipeline import Pipeline

    pipeline = Pipeline(settings, council=council)
    (verdict,) = pipeline.label(pipeline.ingest(SyntheticSource(count=1)))
    assert verdict.labels == []
    (candidate,) = verdict.candidates
    assert (candidate.agree, candidate.disagree, candidate.unsure) == (["a"], ["b"], ["c"])


class RejectingModerator:
    model = "scripted:moderator"

    def moderate(self, image, candidates, n_experts):
        decisions = [
            {
                "candidate_id": c.id,
                "accept": False,
                "label_type": c.label_type,
                "severity": c.severity,
                "description": "",
                "rationale": "shadow, not a lip",
            }
            for c in candidates
        ]
        return ModeratorReport.model_validate({"decisions": decisions, "summary": ""}), Usage()


class FailingModerator:
    model = "scripted:broken"

    def moderate(self, image, candidates, n_experts):
        raise RuntimeError("unavailable")


def test_moderator_override_is_recorded(pipeline):
    pipeline.council.moderator = RejectingModerator()
    (verdict,) = pipeline.label(pipeline.ingest(SyntheticSource(count=1)))
    assert verdict.labels == []
    assert verdict.overrides == [1]


def test_vote_stands_when_the_moderator_fails(pipeline):
    pipeline.council.moderator = FailingModerator()
    (verdict,) = pipeline.label(pipeline.ingest(SyntheticSource(count=1)))
    assert len(verdict.labels) == 1
    assert "unavailable" in verdict.moderator_error


def test_a_failing_expert_is_left_out_of_the_count(settings):
    class Broken(ScriptedExpert):
        def assess(self, image):
            raise RuntimeError("timeout")

    from aera.pipeline import Pipeline

    council = Council(
        experts=[
            ScriptedExpert("a", report({})),
            ScriptedExpert("b", report({})),
            Broken("c", report()),
        ]
    )
    pipeline = Pipeline(settings, council=council)
    (verdict,) = pipeline.label(pipeline.ingest(SyntheticSource(count=1)))
    assert verdict.n_experts == 2
    assert verdict.labels[0].agreement == 1.0


def test_council_rejects_duplicate_names():
    with pytest.raises(ValueError):
        Council(experts=[ScriptedExpert("a", report()), ScriptedExpert("a", report())])


def test_confidence_grows_with_agreement_and_with_council_size():
    from aera.schema import confidence_level, vote_confidence

    one, two, three = vote_confidence(1, 0, 1), vote_confidence(2, 0, 2), vote_confidence(3, 0, 3)
    assert (one, two, three) == (0.667, 0.75, 0.8)
    assert vote_confidence(1, 0, 3) < vote_confidence(2, 0, 3) < one < two < three
    assert vote_confidence(2, 0, 3) < vote_confidence(2, 1, 3) < three  # unsure beats disagree
    assert vote_confidence(0, 0, 0) == 0.0
    assert [confidence_level(c) for c in (0.8, 0.75, 0.667, 0.6, 0.4)] == [
        "high",
        "high",
        "medium",
        "medium",
        "low",
    ]


def test_frame_can_carry_several_labels_each_with_its_own_confidence(settings):
    """Two findings in one frame; a lone expert's label ranks below a confirmed one."""
    from aera.pipeline import Pipeline

    pole = {"label_type": "Obstacle", "box": [0.0, 0.0, 0.2, 0.3], "description": "pole"}
    council = Council(
        experts=[
            ScriptedExpert("a", report({}, pole)),
            ScriptedExpert("b", report({}), stance="agree"),
            ScriptedExpert("c", report({}), stance="disagree"),
        ]
    )
    pipeline = Pipeline(settings, council=council)
    (verdict,) = pipeline.label(pipeline.ingest(SyntheticSource(count=1)))
    record = verdict.frame_labels()
    assert [
        (item["label_type"], item["confidence"], item["status"]) for item in record["labels"]
    ] == [
        ("SurfaceProblem", 0.8, "accepted"),
        ("Obstacle", 0.6, "accepted"),
    ]
    stored = pipeline.labeled.labels(min_confidence=0.75)
    assert [label.label_type for label in stored] == ["SurfaceProblem"]


def test_a_thin_council_still_labels_with_lower_confidence(settings):
    class Broken(ScriptedExpert):
        def assess(self, image):
            raise RuntimeError("declined")

    from aera.pipeline import Pipeline

    council = Council(
        experts=[ScriptedExpert("a", report({})), Broken("b", report()), Broken("c", report())]
    )
    pipeline = Pipeline(settings, council=council)
    (verdict,) = pipeline.label(pipeline.ingest(SyntheticSource(count=1)))
    record = verdict.frame_labels()
    assert (record["experts_reporting"], record["experts_missing"]) == (1, ["b", "c"])
    assert verdict.labels[0].confidence == 0.667
    assert verdict.labels[0].confidence_level == "medium"


def test_rejected_candidates_stay_in_the_frame_record(pipeline):
    pipeline.council.moderator = RejectingModerator()
    (verdict,) = pipeline.label(pipeline.ingest(SyntheticSource(count=1)))
    (item,) = verdict.frame_labels()["labels"]
    assert (item["status"], item["decided_by"], item["rationale"]) == (
        "rejected",
        "moderator",
        "shadow, not a lip",
    )
    assert item["confidence"] == 0.6
