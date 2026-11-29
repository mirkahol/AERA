"""Export labels in the shape of Project Sidewalk's raw-labels GeoJSON.

Field names follow Project Sidewalk's public ``/v3/api/rawLabels`` records where
AERA has an equivalent, so the two datasets can be loaded and compared with the
same code. Fields specific to AERA carry an ``aera_`` prefix.

Project Sidewalk's public API is read-only, so this module writes files; it does
not submit anything to Project Sidewalk.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from aera.schema import Capture, Label

PANO_SOURCE = "aera"

CSV_FIELDS = [
    "label_id",
    "label_type",
    "severity",
    "latitude",
    "longitude",
    "description",
    "tags",
    "time_created",
    "agree_count",
    "disagree_count",
    "unsure_count",
    "aera_experts",
    "aera_agreement",
    "aera_confidence",
    "aera_confidence_level",
    "aera_capture_id",
    "aera_session_id",
    "aera_box",
    "aera_rationale",
]


def to_feature(label: Label, capture: Capture | None = None) -> dict:
    """One label as a GeoJSON Feature. Labels with no GPS fix get a null geometry."""
    geometry = None
    if label.lat is not None and label.lon is not None:
        geometry = {"type": "Point", "coordinates": [label.lon, label.lat]}
    x0, y0, x1, y1 = label.box
    properties = {
        "label_id": label.id,
        "label_type": label.label_type,
        "severity": label.severity,
        "tags": label.tags,
        "description": label.description,
        "time_created": label.captured_at.isoformat(),
        "image_capture_date": label.captured_at.strftime("%Y-%m"),
        "pano_source": PANO_SOURCE,
        "pano_id": label.capture_id,
        "pano_width": capture.width if capture else None,
        "pano_height": capture.height if capture else None,
        "pano_x": round((x0 + x1) / 2 * capture.width) if capture else None,
        "pano_y": round((y0 + y1) / 2 * capture.height) if capture else None,
        "camera_heading": capture.gps.heading_deg if capture and capture.gps else None,
        "agree_count": label.agree_count,
        "disagree_count": label.disagree_count,
        "unsure_count": label.unsure_count,
        "validations": [{"validator_type": "AI", "validation": "Agree"}] * label.agree_count
        + [{"validator_type": "AI", "validation": "Disagree"}] * label.disagree_count
        + [{"validator_type": "AI", "validation": "Unsure"}] * label.unsure_count,
        "aera_experts": label.n_experts,
        "aera_agreement": label.agreement,
        "aera_confidence": label.confidence,
        "aera_confidence_level": label.confidence_level,
        "aera_session_id": label.session_id,
        "aera_box": [round(v, 4) for v in label.box],
        "aera_gps_accuracy_m": capture.gps.accuracy_m if capture and capture.gps else None,
        "aera_rationale": label.rationale,
    }
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def to_geojson(labels: Iterable[Label], captures: Mapping[str, Capture] | None = None) -> dict:
    captures = captures or {}
    return {
        "type": "FeatureCollection",
        "features": [to_feature(label, captures.get(label.capture_id)) for label in labels],
    }


def write_geojson(
    path: str | Path, labels: Iterable[Label], captures: Mapping[str, Capture] | None = None
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_geojson(labels, captures), indent=2))
    return path


def write_csv(path: str | Path, labels: Iterable[Label]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for label in labels:
            writer.writerow(
                {
                    "label_id": label.id,
                    "label_type": label.label_type,
                    "severity": label.severity,
                    "latitude": label.lat,
                    "longitude": label.lon,
                    "description": label.description,
                    "tags": "; ".join(label.tags),
                    "time_created": label.captured_at.isoformat(),
                    "agree_count": label.agree_count,
                    "disagree_count": label.disagree_count,
                    "unsure_count": label.unsure_count,
                    "aera_experts": label.n_experts,
                    "aera_agreement": label.agreement,
                    "aera_confidence": label.confidence,
                    "aera_confidence_level": label.confidence_level,
                    "aera_capture_id": label.capture_id,
                    "aera_session_id": label.session_id,
                    "aera_box": " ".join(f"{v:.4f}" for v in label.box),
                    "aera_rationale": label.rationale,
                }
            )
    return path
