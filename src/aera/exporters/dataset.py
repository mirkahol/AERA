"""Assemble a self-describing dataset folder, ready to archive or deposit.

Layout::

    README.md                  datasheet: what, how, counts, caveats
    labels.geojson             accepted labels, Project Sidewalk field names
    labels.csv                 the same, flat
    captures.csv               every frame: time, position, image file, checksum
    frame_labels.jsonl         one line per frame: all its labels, each with a confidence
    council_transcripts.jsonl  one line per frame: every report, vote and decision
    images.zip                 the frames (blurred unless told otherwise)
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from aera import __version__
from aera.config import estimate_cost
from aera.council.consensus import fleiss_kappa
from aera.exporters import sidewalk
from aera.pipeline import Pipeline
from aera.privacy import Redactor, redacted_image
from aera.schema import Capture, Label, Verdict

ImageMode = Literal["redacted", "original", "none"]


def build_dataset(
    pipeline: Pipeline,
    out_dir: str | Path,
    session_id: str | None = None,
    images: ImageMode = "redacted",
    coordinate_decimals: int | None = None,
    redactor: Redactor | None = None,
) -> list[Path]:
    """Write the dataset to ``out_dir`` and return the files to deposit.

    ``coordinate_decimals`` rounds published positions (4 decimals is about 10 m),
    for surveys that start or end at a private address.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    captures = pipeline.raw.captures(session_id)
    labels = pipeline.labeled.labels(session_id)
    verdicts = pipeline.labeled.verdicts(session_id)

    if coordinate_decimals is not None:
        captures = [_coarsen(c, coordinate_decimals) for c in captures]
        for label in labels:
            if label.lat is not None and label.lon is not None:
                label.lat = round(label.lat, coordinate_decimals)
                label.lon = round(label.lon, coordinate_decimals)
    by_id = {c.id: c for c in captures}

    files = [
        sidewalk.write_geojson(out / "labels.geojson", labels, by_id),
        sidewalk.write_csv(out / "labels.csv", labels),
        _write_captures(out / "captures.csv", captures, images),
        _write_frame_labels(out / "frame_labels.jsonl", verdicts),
        _write_transcripts(out / "council_transcripts.jsonl", verdicts),
    ]
    if images != "none" and captures:
        if images == "redacted":
            redactor = redactor or Redactor()
        files.append(_zip_images(out / "images.zip", pipeline, captures, images, redactor))
    readme = out / "README.md"
    readme.write_text(_datasheet(captures, labels, verdicts, images, coordinate_decimals))
    return [readme, *files]


def agreement_kappa(verdicts: list[Verdict]) -> float | None:
    """Fleiss' kappa over every candidate finding: did each expert agree or not.

    Uses only frames where the whole council reported, so every candidate has the
    same number of raters. An "unsure" vote is counted as not agreeing.
    """
    if not verdicts:
        return None
    full = max(len(v.experts) for v in verdicts)
    ratings = [
        [len(c.agree), full - len(c.agree)]
        for v in verdicts
        if v.n_experts == full
        for c in v.candidates
    ]
    return fleiss_kappa(ratings)


def _coarsen(capture: Capture, decimals: int) -> Capture:
    if capture.gps is None:
        return capture
    gps = capture.gps.model_copy(
        update={"lat": round(capture.gps.lat, decimals), "lon": round(capture.gps.lon, decimals)}
    )
    return capture.model_copy(update={"gps": gps})


def _write_captures(path: Path, captures: list[Capture], images: ImageMode) -> Path:
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "capture_id",
                "session_id",
                "captured_at",
                "latitude",
                "longitude",
                "gps_accuracy_m",
                "heading_deg",
                "gps_source",
                "width",
                "height",
                "image_file",
                "original_sha256",
            ]
        )
        for c in captures:
            gps = c.gps
            writer.writerow(
                [
                    c.id,
                    c.session_id,
                    c.captured_at.isoformat(),
                    gps.lat if gps else "",
                    gps.lon if gps else "",
                    gps.accuracy_m if gps and gps.accuracy_m is not None else "",
                    gps.heading_deg if gps and gps.heading_deg is not None else "",
                    gps.source if gps else "",
                    c.width,
                    c.height,
                    f"images/{c.id}.jpg" if images != "none" else "",
                    c.sha256,
                ]
            )
    return path


def _write_frame_labels(path: Path, verdicts: list[Verdict]) -> Path:
    with open(path, "w") as fh:
        for verdict in verdicts:
            fh.write(json.dumps(verdict.frame_labels()) + "\n")
    return path


def _write_transcripts(path: Path, verdicts: list[Verdict]) -> Path:
    with open(path, "w") as fh:
        for verdict in verdicts:
            fh.write(verdict.model_dump_json() + "\n")
    return path


def _zip_images(
    path: Path,
    pipeline: Pipeline,
    captures: list[Capture],
    images: ImageMode,
    redactor: Redactor | None,
) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for capture in captures:
            if images == "redacted":
                source = redacted_image(pipeline.settings, capture, redactor)
            else:
                source = pipeline.settings.data_dir / capture.image_path
            archive.write(source, f"images/{capture.id}.jpg")
    return path


def _datasheet(
    captures: list[Capture],
    labels: list[Label],
    verdicts: list[Verdict],
    images: ImageMode,
    coordinate_decimals: int | None,
) -> str:
    by_type = Counter(label.label_type for label in labels)
    experts = sorted({e for v in verdicts for e in v.experts})
    moderators = sorted({v.moderator for v in verdicts if v.moderator})
    candidates = sum(len(v.candidates) for v in verdicts)
    overrides = sum(len(v.overrides) for v in verdicts)
    kappa = agreement_kappa(verdicts)
    times = [c.captured_at for c in captures]
    span = f"{min(times):%Y-%m-%d} to {max(times):%Y-%m-%d}" if times else "n/a"

    cost, priced = 0.0, True
    for verdict in verdicts:
        for model, usage in verdict.usage_by_model().items():
            dollars = estimate_cost(model, usage.input_tokens, usage.output_tokens)
            priced = priced and (dollars is not None or model.startswith("scripted:"))
            cost += dollars or 0.0

    image_note = {
        "redacted": "Faces, licence plates and house numbers were located by a vision model "
        "and blurred. Detection is automatic and may have missed some; report any you find.",
        "original": "Images are published as captured, with no blurring.",
        "none": "Images are not included in this release.",
    }[images]
    position_note = (
        f"Coordinates are rounded to {coordinate_decimals} decimal places."
        if coordinate_decimals is not None
        else "Coordinates are as recorded; see `gps_accuracy_m` and `gps_source` per frame."
    )
    type_rows = "\n".join(f"| {name} | {count} |" for name, count in sorted(by_type.items()))
    return f"""# AERA sidewalk accessibility dataset

Generated by AERA {__version__} on {datetime.now(timezone.utc):%Y-%m-%d}.

Street-level frames collected on foot-height camera surveys of sidewalks, with
accessibility labels assigned by a moderated council of vision-language models.
Labels use the Project Sidewalk label types and its 1-3 severity scale.

## Contents

| File | What it holds |
|---|---|
| `labels.geojson` | Accepted labels as GeoJSON points, Project Sidewalk field names |
| `labels.csv` | The same labels as a flat table |
| `captures.csv` | Every frame: time, position, image file, checksum of the original |
| `frame_labels.jsonl` | Per frame: every label with its confidence, rejected ones included |
| `council_transcripts.jsonl` | Per frame: every expert report, vote and moderator decision |
| `images.zip` | The frames ({images}) |

## Summary

| | |
|---|---|
| Frames | {len(captures)} |
| Frames reviewed by the council | {len(verdicts)} |
| Capture dates | {span} |
| Candidate findings raised | {candidates} |
| Labels accepted | {len(labels)} |
| Moderator decisions against the majority vote | {overrides} |
| Fleiss' kappa, expert agreement on candidates | {"n/a" if kappa is None else f"{kappa:.3f}"} |
| Council experts | {", ".join(experts) or "n/a"} |
| Moderator | {", ".join(moderators) or "none (majority vote)"} |
| Estimated model cost (USD) | {f"{cost:.2f}" if priced else "n/a"} |

### Labels by type

| Label type | Count |
|---|---|
{type_rows or "| (none) | 0 |"}

## How the labels were made

1. Each council expert examined each frame independently.
2. Reports were merged into candidate findings. A candidate that some experts had
   not reported went back to those experts for an agree / disagree / unsure vote.
3. A moderator reviewed the frame, the candidates and the votes, and decided which
   became labels. `agree_count`, `disagree_count` and `unsure_count` give the
   expert vote behind every label; the transcripts give the full record.

### Confidence

Every label has a `confidence` between 0 and 1, computed from the votes as
`(agree + 0.5 * unsure + 1) / (experts + 2)`. It grows with the share of experts
agreeing and with the number of experts who examined the frame, so a finding
seen by one expert alone (0.67) ranks below one confirmed by two of two (0.75)
or three of three (0.80). When an expert could not report on a frame, the
remaining experts still label it and the confidence reflects the smaller
council. `confidence_level` bands it: high from 0.75, medium from 0.60, else low.
`frame_labels.jsonl` also lists the candidates the council rejected, so a
different threshold can be applied afterwards.

## Limits to keep in mind

- Labels come from models reading single photos. Nothing was measured, and no
  label is a finding of legal non-compliance. Treat them as places to inspect.
- {image_note}
- {position_note}
- A label's position is the camera's position when the frame was taken, not the
  position of the defect itself.
"""
