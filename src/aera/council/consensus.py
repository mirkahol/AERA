"""Turning separate expert reports into shared candidates, and votes into agreement.

This module is pure arithmetic with no model calls, so the consensus rule a paper
reports is exactly the code here.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from aera.schema import Box, Candidate, Opinion


def clean_box(box: Sequence[float]) -> Box:
    """Clamp a box to the image and order its corners. Bad input becomes the full frame."""
    if len(box) != 4:
        return [0.0, 0.0, 1.0, 1.0]
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _centre_inside(a: Box, b: Box) -> bool:
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def same_finding(a: Box, b: Box, iou_threshold: float) -> bool:
    """Two boxes of one label type mark the same thing if they overlap enough.

    Models box the same defect with different tightness, so a small box sitting
    inside a larger one also counts.
    """
    return iou(a, b) >= iou_threshold or _centre_inside(a, b) or _centre_inside(b, a)


def build_candidates(opinions: Sequence[Opinion], iou_threshold: float = 0.2) -> list[Candidate]:
    """Merge every expert's observations into one list of candidate findings.

    Observations of the same label type whose boxes mark the same place become a
    single candidate proposed by several experts. An expert can back a candidate
    only once, so two nearby defects reported by one expert stay separate.
    """
    groups: list[dict] = []
    for opinion in opinions:
        if opinion.report is None or not opinion.report.usable:
            continue
        for observation in opinion.report.observations:
            box = clean_box(observation.box)
            match = next(
                (
                    g
                    for g in groups
                    if g["label_type"] == observation.label_type
                    and opinion.expert not in g["descriptions"]
                    and same_finding(box, g["boxes"][0], iou_threshold)
                ),
                None,
            )
            if match is None:
                match = {
                    "label_type": observation.label_type,
                    "boxes": [],
                    "severities": [],
                    "descriptions": {},
                    "tags": [],
                }
                groups.append(match)
            match["boxes"].append(box)
            match["severities"].append(observation.severity)
            match["descriptions"][opinion.expert] = observation.description
            match["tags"].extend(t for t in observation.tags if t not in match["tags"])

    candidates = []
    for index, group in enumerate(groups, start=1):
        proposers = list(group["descriptions"])
        candidates.append(
            Candidate(
                id=index,
                label_type=group["label_type"],
                severity=median_severity(group["severities"]),
                box=[statistics.fmean(b[i] for b in group["boxes"]) for i in range(4)],
                descriptions=group["descriptions"],
                tags=group["tags"],
                proposed_by=proposers,
                agree=list(proposers),
            )
        )
    return candidates


def median_severity(severities: Sequence[int]) -> int:
    """Median on the 1-3 scale; a tie between two levels takes the higher one."""
    return min(3, max(1, int(statistics.median_high(severities))))


def majority(candidate: Candidate, n_experts: int, quorum: float = 0.5) -> bool:
    """True when more than ``quorum`` of the council agrees with the candidate."""
    return candidate.agreement(n_experts) > quorum


def fleiss_kappa(ratings: Sequence[Sequence[int]]) -> float | None:
    """Fleiss' kappa for ``ratings[item][category]`` = number of raters choosing it.

    Every item must have the same number of raters. Returns ``None`` when kappa
    is undefined (no items, one rater, or all raters always in one category).
    """
    items = [row for row in ratings if sum(row) > 0]
    if not items:
        return None
    n = sum(items[0])
    if n < 2 or any(sum(row) != n for row in items):
        return None
    total = len(items) * n
    p_category = [sum(row[j] for row in items) / total for j in range(len(items[0]))]
    p_item = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in items]
    observed = statistics.fmean(p_item)
    expected = sum(p * p for p in p_category)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)
