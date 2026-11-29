"""Write frames from a source into the Raw DB."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from aera.capture.gps import GpsTrack
from aera.capture.sources import FrameSource
from aera.schema import Capture
from aera.storage import RawDB


def new_session_id(source_name: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", source_name.lower()).strip("-")[:40]
    return f"{stamp}-{slug}" if slug else stamp


def ingest(
    source: FrameSource,
    raw_db: RawDB,
    data_dir: str | Path,
    session_id: str | None = None,
    track: GpsTrack | None = None,
) -> Iterator[Capture]:
    """Store every frame from ``source`` and yield its :class:`Capture` as it lands.

    This is a generator so a caller can act on each frame the moment it is stored,
    which is how live mode works. A ``track`` overrides a frame's own GPS fix
    wherever the track covers that moment.
    """
    data_dir = Path(data_dir)
    session_id = session_id or new_session_id(source.name)
    frames_dir = data_dir / "frames" / session_id
    frames_dir.mkdir(parents=True, exist_ok=True)
    raw_db.add_session(session_id, source.name)

    for frame in source.frames():
        gps = (track.at(frame.captured_at) if track else None) or frame.gps
        with Image.open(io.BytesIO(frame.jpeg)) as image:
            width, height = image.size
        capture_id = f"{session_id}_{int(frame.captured_at.timestamp() * 1000)}"
        path = frames_dir / f"{capture_id}.jpg"
        path.write_bytes(frame.jpeg)
        capture = Capture(
            id=capture_id,
            session_id=session_id,
            captured_at=frame.captured_at,
            image_path=str(path.relative_to(data_dir)),
            sha256=hashlib.sha256(frame.jpeg).hexdigest(),
            width=width,
            height=height,
            gps=gps,
            meta=frame.meta,
        )
        raw_db.add_capture(capture)
        yield capture
