from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone

import piexif
import pytest
from PIL import Image

from aera.capture import GpsTrack, ImageFolderSource, SurveyRunSource, SyntheticSource
from aera.capture.gps import bearing
from aera.exporters import mapillary

T0 = datetime(2026, 10, 18, 19, 0, tzinfo=timezone.utc)


def jpeg(size=(64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (90, 90, 90)).save(buffer, "JPEG")
    return buffer.getvalue()


def test_track_interpolates_between_points():
    track = GpsTrack([(T0, 43.0, -79.0), (T0 + timedelta(seconds=10), 43.001, -79.0)])
    fix = track.at(T0 + timedelta(seconds=5))
    assert fix.lat == pytest.approx(43.0005)
    assert fix.heading_deg == pytest.approx(0.0, abs=0.01)
    assert fix.source == "gpx"


def test_track_has_no_position_far_from_any_point():
    track = GpsTrack([(T0, 43.0, -79.0)], max_gap_s=30)
    assert track.at(T0 + timedelta(seconds=20)).lat == 43.0
    assert track.at(T0 + timedelta(minutes=5)) is None
    assert GpsTrack([]).at(T0) is None


def test_bearing_points_east():
    assert bearing(0, 0, 0, 1) == pytest.approx(90.0)


def test_gpx_file_is_parsed(tmp_path):
    gpx = tmp_path / "walk.gpx"
    gpx.write_text(
        '<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        '<trkpt lat="43.9" lon="-78.9"><time>2026-10-18T19:00:00Z</time></trkpt>'
        '<trkpt lat="43.91" lon="-78.9"><time>2026-10-18T19:00:10Z</time></trkpt>'
        "</trkseg></trk></gpx>"
    )
    track = GpsTrack.from_gpx(gpx)
    assert len(track) == 2
    assert track.at(T0).lat == pytest.approx(43.9)


def test_ingest_stores_frames_and_positions(pipeline):
    session = pipeline.ingest(SyntheticSource(count=4))
    captures = pipeline.raw.captures(session)
    assert len(captures) == 4
    assert all((pipeline.settings.data_dir / c.image_path).exists() for c in captures)
    assert captures[0].gps.source == "synthetic"
    assert pipeline.raw.get_capture(captures[0].id) == captures[0]
    assert pipeline.raw.sessions()[0]["with_gps"] == 4


def test_track_overrides_the_frame_position(pipeline):
    start = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    track = GpsTrack([(start, 10.0, 20.0), (start + timedelta(seconds=10), 10.0, 20.0)])
    session = pipeline.ingest(SyntheticSource(count=1), track=track)
    (capture,) = pipeline.raw.captures(session)
    assert (capture.gps.lat, capture.gps.source) == (10.0, "gpx")


def test_survey_run_source_reads_the_robot_format(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "frames" / "1.jpg").write_bytes(jpeg())
    records = [
        {
            "epoch": T0.timestamp(),
            "frame": "frames/1.jpg",
            "sharpness": 900,
            "gps": {"lat": 43.9, "lon": -78.9, "acc_m": 35.0, "source": "mac_browser"},
        },
        {"epoch": T0.timestamp() + 30, "frame": "frames/missing.jpg", "gps": None},
    ]
    (tmp_path / "captures.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    (frame,) = SurveyRunSource(tmp_path).frames()
    assert frame.captured_at == T0
    assert frame.gps.accuracy_m == 35.0
    assert frame.meta == {"sharpness": 900}


def test_mapillary_exif_round_trips_through_the_folder_source(pipeline, tmp_path):
    """Frames prepared for Mapillary carry position and time a photo reader recovers."""
    session = pipeline.ingest(SyntheticSource(count=2, origin=(-33.8688, 151.2093)))
    captures = pipeline.raw.captures(session)
    captures[1] = captures[1].model_copy(update={"gps": None})
    written = mapillary.prepare(captures, pipeline.settings.data_dir, tmp_path / "out")
    assert [p.name for p in written] == [f"{captures[0].id}.jpg"]  # the one without GPS is skipped

    tags = piexif.load(str(written[0]))
    assert tags["GPS"][piexif.GPSIFD.GPSLatitudeRef] == b"S"
    assert tags["Exif"][piexif.ExifIFD.DateTimeOriginal] == b"2026:01:01 12:00:00"

    (frame,) = ImageFolderSource(tmp_path / "out").frames()
    assert frame.gps.lat == pytest.approx(-33.8688, abs=1e-5)
    assert frame.gps.lon == pytest.approx(151.2093, abs=1e-5)
    assert frame.captured_at == captures[0].captured_at


def test_mapillary_upload_needs_the_tool(monkeypatch, tmp_path):
    monkeypatch.setattr(mapillary.shutil, "which", lambda name: None)
    with pytest.raises(mapillary.MapillaryError, match="not installed"):
        mapillary.upload(tmp_path, "someone")


def test_labels_survive_a_second_review(labelled):
    pipeline, session = labelled
    assert len(pipeline.labeled.labels(session)) == 3
    assert pipeline.label(session) == []  # already reviewed
    pipeline.label(session, force=True)
    assert len(pipeline.labeled.labels(session)) == 3  # replaced, not duplicated
    assert len(pipeline.labeled.verdicts(session)) == 3
    assert pipeline.labeled.labels(session, min_agreement=0.9) == []
    assert pipeline.labeled.labels("another-session") == []
