"""Export labels as a YOLO detection dataset.

This feeds the custom detector that is future work in the paper: council labels
become training data for a small model that can run on the robot itself.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from aera.schema import Capture, Label, LabelType

CLASSES = [t.value for t in LabelType]


def yolo_line(label: Label) -> str:
    """``class x_centre y_centre width height``, all normalised to 0-1."""
    x0, y0, x1, y1 = label.box
    return (
        f"{CLASSES.index(label.label_type)} "
        f"{(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
    )


def export_yolo(
    captures: Iterable[Capture],
    labels: Iterable[Label],
    data_dir: str | Path,
    out_dir: str | Path,
    reviewed: Iterable[str] | None = None,
) -> Path:
    """Write ``images/``, ``labels/`` and ``data.yaml`` under ``out_dir``.

    Only frames the council reviewed are exported: a reviewed frame with no labels
    is a true negative, an unreviewed frame is unknown. Pass the reviewed capture
    ids as ``reviewed``; by default only frames with at least one label are used.
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    by_capture: dict[str, list[Label]] = defaultdict(list)
    for label in labels:
        by_capture[label.capture_id].append(label)
    keep = set(reviewed) if reviewed is not None else set(by_capture)

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    for capture in captures:
        if capture.id not in keep:
            continue
        shutil.copyfile(data_dir / capture.image_path, out_dir / "images" / f"{capture.id}.jpg")
        lines = [yolo_line(label) for label in by_capture.get(capture.id, [])]
        (out_dir / "labels" / f"{capture.id}.txt").write_text("\n".join(lines))

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    config = out_dir / "data.yaml"
    config.write_text(f"path: .\ntrain: images\nval: images\nnames:\n{names}\n")
    return config
