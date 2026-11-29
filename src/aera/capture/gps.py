"""GPS tracks: position for a frame by its timestamp.

A phone or the robot's GPS sensor records a GPX track during the walk; each frame
is then placed on that track by time, which is far more accurate than a single
coarse fix taken at capture.
"""

from __future__ import annotations

import bisect
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from aera.schema import GpsFix


class GpsTrack:
    """Timestamped points, interpolated linearly between neighbours."""

    def __init__(self, points: Iterable[tuple[datetime, float, float]], max_gap_s: float = 30.0):
        self._points = sorted((_utc(t).timestamp(), lat, lon) for t, lat, lon in points)
        self._times = [p[0] for p in self._points]
        self.max_gap_s = max_gap_s

    def __len__(self) -> int:
        return len(self._points)

    @classmethod
    def from_gpx(cls, *paths: str | Path, max_gap_s: float = 30.0) -> GpsTrack:
        points = []
        for path in paths:
            for element in ET.parse(path).iter():
                if not element.tag.endswith("trkpt"):
                    continue
                time = next((c.text for c in element if c.tag.endswith("time") and c.text), None)
                if time is None:
                    continue
                stamp = datetime.fromisoformat(time.strip().replace("Z", "+00:00"))
                points.append((stamp, float(element.attrib["lat"]), float(element.attrib["lon"])))
        return cls(points, max_gap_s=max_gap_s)

    def at(self, when: datetime) -> GpsFix | None:
        """Position at ``when``, or ``None`` if the track has no point near that moment."""
        if not self._points:
            return None
        t = _utc(when).timestamp()
        i = bisect.bisect_left(self._times, t)
        before = self._points[i - 1] if i > 0 else None
        after = self._points[i] if i < len(self._points) else None
        near = [p for p in (before, after) if p and abs(p[0] - t) <= self.max_gap_s]
        if not near:
            return None
        if before and after and len(near) == 2 and after[0] > before[0]:
            f = (t - before[0]) / (after[0] - before[0])
            lat = before[1] + f * (after[1] - before[1])
            lon = before[2] + f * (after[2] - before[2])
        else:
            lat, lon = min(near, key=lambda p: abs(p[0] - t))[1:]
        heading = None
        if before and after and (before[1], before[2]) != (after[1], after[2]):
            heading = bearing(before[1], before[2], after[1], after[2])
        return GpsFix(lat=lat, lon=lon, heading_deg=heading, source="gpx")


def bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing in degrees from point 1 to point 2."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360


def _utc(when: datetime) -> datetime:
    return when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when
