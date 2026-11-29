"""Upload survey frames to Mapillary as open street-level imagery.

Mapillary's supported route for programmatic upload is its own command-line
tool, ``mapillary_tools``. This module prepares a folder that tool accepts
(JPEGs carrying GPS position and capture time in EXIF) and then runs it.

One-time setup on the machine doing the upload::

    pip install 'aera[mapillary]'
    mapillary_tools authenticate --user_name YOUR_MAPILLARY_USER

Mapillary blurs faces and licence plates on its side, so original frames are sent.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Iterable
from datetime import timezone
from fractions import Fraction
from pathlib import Path

import piexif

from aera.schema import Capture


class MapillaryError(RuntimeError):
    pass


def _dms(value: float) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    value = abs(value)
    degrees = int(value)
    minutes = int((value - degrees) * 60)
    seconds = Fraction((value - degrees - minutes / 60) * 3600).limit_denominator(10000)
    return (degrees, 1), (minutes, 1), (seconds.numerator, seconds.denominator)


def exif_bytes(capture: Capture) -> bytes:
    """EXIF block with the position and time Mapillary needs for one frame."""
    if capture.gps is None:
        raise MapillaryError(f"capture {capture.id} has no GPS fix")
    utc = capture.captured_at.astimezone(timezone.utc)
    gps = {
        piexif.GPSIFD.GPSVersionID: (2, 3, 0, 0),
        piexif.GPSIFD.GPSLatitudeRef: "N" if capture.gps.lat >= 0 else "S",
        piexif.GPSIFD.GPSLatitude: _dms(capture.gps.lat),
        piexif.GPSIFD.GPSLongitudeRef: "E" if capture.gps.lon >= 0 else "W",
        piexif.GPSIFD.GPSLongitude: _dms(capture.gps.lon),
        piexif.GPSIFD.GPSDateStamp: utc.strftime("%Y:%m:%d"),
        piexif.GPSIFD.GPSTimeStamp: ((utc.hour, 1), (utc.minute, 1), (utc.second, 1)),
    }
    if capture.gps.heading_deg is not None:
        heading = Fraction(capture.gps.heading_deg % 360).limit_denominator(100)
        gps[piexif.GPSIFD.GPSImgDirectionRef] = "T"
        gps[piexif.GPSIFD.GPSImgDirection] = (heading.numerator, heading.denominator)
    stamp = utc.strftime("%Y:%m:%d %H:%M:%S")
    exif = {
        piexif.ExifIFD.DateTimeOriginal: stamp,
        piexif.ExifIFD.OffsetTimeOriginal: "+00:00",
        piexif.ExifIFD.SubSecTimeOriginal: f"{utc.microsecond // 1000:03d}",
    }
    zeroth = {piexif.ImageIFD.Software: "AERA", piexif.ImageIFD.DateTime: stamp}
    return piexif.dump({"0th": zeroth, "Exif": exif, "GPS": gps})


def prepare(captures: Iterable[Capture], data_dir: str | Path, out_dir: str | Path) -> list[Path]:
    """Copy geotagged frames into ``out_dir`` with EXIF written. Frames lacking GPS are skipped.

    Files are named by capture time so Mapillary orders the sequence correctly.
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for capture in sorted(captures, key=lambda c: c.captured_at):
        if capture.gps is None:
            continue
        target = out_dir / f"{capture.id}.jpg"
        shutil.copyfile(data_dir / capture.image_path, target)
        piexif.insert(exif_bytes(capture), str(target))
        written.append(target)
    return written


def find_tool() -> str | None:
    """Path to ``mapillary_tools``: on PATH, or installed beside this Python."""
    found = shutil.which("mapillary_tools")
    if found:
        return found
    beside = Path(sys.executable).parent / "mapillary_tools"
    return str(beside) if beside.exists() else None


def upload(
    folder: str | Path,
    user_name: str,
    organization_key: str | None = None,
    check_only: bool = False,
) -> subprocess.CompletedProcess:
    """Run ``mapillary_tools`` on a prepared folder.

    With ``check_only`` the folder is validated by ``mapillary_tools process`` and
    nothing is sent. Otherwise the images are uploaded to ``user_name``'s account,
    where they become public under Mapillary's licence.
    """
    tool = find_tool()
    if tool is None:
        raise MapillaryError("mapillary_tools is not installed: pip install 'aera[mapillary]'")
    if check_only:
        command = [tool, "process", str(folder)]
    else:
        if not user_name:
            raise MapillaryError("a Mapillary user name is needed (MAPILLARY_USER_NAME)")
        command = [tool, "process_and_upload", str(folder), "--user_name", user_name]
        if organization_key:
            command += ["--organization_key", organization_key]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise MapillaryError(
            f"{' '.join(command[1:3])} failed ({result.returncode}):\n"
            f"{(result.stderr or result.stdout)[-2000:]}"
        )
    return result
