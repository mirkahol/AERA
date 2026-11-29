"""Frame sources: where images and their positions come from.

A source is anything that yields :class:`Frame` objects. The robot's onboard
computer, a folder of photos, a video file and a synthetic generator all look
the same to the rest of the pipeline, so the council can be developed and
evaluated without the robot.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from PIL import Image, ImageDraw

from aera.schema import GpsFix

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class Frame:
    """One image with the time and, if known, the place it was taken."""

    jpeg: bytes
    captured_at: datetime
    gps: GpsFix | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class FrameSource(Protocol):
    """Implement this to connect a new camera, robot or dataset."""

    name: str

    def frames(self) -> Iterator[Frame]: ...


class ImageFolderSource:
    """A folder of photos, in file-name order. Time and GPS are read from EXIF."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.name = f"folder:{self.folder.name}"

    def frames(self) -> Iterator[Frame]:
        paths = sorted(p for p in self.folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        for path in paths:
            with Image.open(path) as image:
                captured_at, gps = _read_exif(image)
                jpeg = _to_jpeg(image)
            if captured_at is None:
                captured_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            yield Frame(jpeg=jpeg, captured_at=captured_at, gps=gps, meta={"file": path.name})


class SurveyRunSource:
    """A survey run folder written by the AERA robot panel.

    Expects ``captures.jsonl`` (one JSON record per line with ``epoch``, ``frame``
    and optional ``gps``) next to the frames it refers to.
    """

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.name = f"run:{self.run_dir.name}"

    def frames(self) -> Iterator[Frame]:
        with open(self.run_dir / "captures.jsonl") as fh:
            records = [json.loads(line) for line in fh if line.strip()]
        for record in records:
            path = self.run_dir / record["frame"]
            if not path.exists():
                continue
            gps = None
            fix = record.get("gps")
            if fix:
                gps = GpsFix(
                    lat=fix["lat"],
                    lon=fix["lon"],
                    accuracy_m=fix.get("acc_m"),
                    source=fix.get("source", "unknown"),
                )
            meta = {k: record[k] for k in ("sharpness", "pose", "manual", "note") if k in record}
            yield Frame(
                jpeg=path.read_bytes(),
                captured_at=datetime.fromtimestamp(record["epoch"], tz=timezone.utc),
                gps=gps,
                meta=meta,
            )


class VideoSource:
    """A video file sampled at ``fps`` frames per second.

    Video files carry no per-frame clock, so ``start`` gives the moment recording
    began. Needs the ``video`` extra (``pip install 'aera[video]'``).
    """

    def __init__(self, path: str | Path, start: datetime, fps: float = 1.0):
        self.path = Path(path)
        self.start = start
        self.fps = fps
        self.name = f"video:{self.path.name}"

    def frames(self) -> Iterator[Frame]:
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("VideoSource needs OpenCV: pip install 'aera[video]'") from exc

        video = cv2.VideoCapture(str(self.path))
        try:
            native_fps = video.get(cv2.CAP_PROP_FPS) or 30.0
            step = max(1, round(native_fps / self.fps))
            index = 0
            while True:
                ok, image = video.read()
                if not ok:
                    break
                if index % step == 0:
                    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok:
                        yield Frame(
                            jpeg=buffer.tobytes(),
                            captured_at=self.start + timedelta(seconds=index / native_fps),
                            meta={"video_frame": index},
                        )
                index += 1
        finally:
            video.release()


class SyntheticSource:
    """Generated frames along a short straight route, for demos and tests.

    The images are flat grey with a frame number: enough to exercise storage and
    the exporters, and not meant to be labelled by real models.
    """

    name = "synthetic"

    def __init__(
        self,
        count: int = 5,
        start: datetime | None = None,
        origin: tuple[float, float] = (43.6532, -79.3832),
        interval_s: float = 5.0,
    ):
        self.count = count
        self.start = start or datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        self.origin = origin
        self.interval_s = interval_s

    def frames(self) -> Iterator[Frame]:
        for i in range(self.count):
            image = Image.new("RGB", (640, 480), (128, 128, 128))
            ImageDraw.Draw(image).text((20, 20), f"AERA synthetic frame {i}", fill=(255, 255, 255))
            yield Frame(
                jpeg=_to_jpeg(image),
                captured_at=self.start + timedelta(seconds=i * self.interval_s),
                gps=GpsFix(
                    lat=self.origin[0] + i * 0.00005,
                    lon=self.origin[1],
                    accuracy_m=5.0,
                    heading_deg=0.0,
                    source="synthetic",
                ),
                meta={"index": i},
            )


def _to_jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def _read_exif(image: Image.Image) -> tuple[datetime | None, GpsFix | None]:
    exif = image.getexif()
    captured_at = None
    detail = exif.get_ifd(0x8769)  # Exif sub-IFD
    stamp = detail.get(0x9003) or exif.get(0x0132)  # DateTimeOriginal, DateTime
    if stamp:
        try:
            captured_at = datetime.strptime(str(stamp), "%Y:%m:%d %H:%M:%S")
            offset = detail.get(0x9011)  # OffsetTimeOriginal, e.g. "-04:00"
            if offset:
                captured_at = datetime.fromisoformat(f"{captured_at.isoformat()}{offset}")
            else:
                captured_at = captured_at.astimezone()  # camera clock taken as local time
        except ValueError:
            captured_at = None

    gps = None
    block = exif.get_ifd(0x8825)  # GPS IFD
    if block.get(2) and block.get(4):
        try:
            lat = _degrees(block[2]) * (-1 if block.get(1) == "S" else 1)
            lon = _degrees(block[4]) * (-1 if block.get(3) == "W" else 1)
            heading = float(block[17]) if block.get(17) is not None else None
            gps = GpsFix(lat=lat, lon=lon, heading_deg=heading, source="exif")
        except (TypeError, ValueError, ZeroDivisionError):
            gps = None
    return captured_at, gps


def _degrees(dms: Any) -> float:
    d, m, s = (float(v) for v in dms)
    return d + m / 60 + s / 3600
