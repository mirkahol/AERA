from __future__ import annotations

import csv
import io
import json
import zipfile

import pytest
from PIL import Image

from aera import cli, privacy
from aera.exporters import emailer, sidewalk, zenodo
from aera.exporters.dataset import agreement_kappa, build_dataset
from aera.exporters.yolo import CLASSES, export_yolo


def test_sidewalk_geojson_uses_project_sidewalk_fields(labelled):
    pipeline, session = labelled
    labels = pipeline.labeled.labels(session)
    captures = {c.id: c for c in pipeline.raw.captures(session)}
    collection = sidewalk.to_geojson(labels, captures)
    feature = collection["features"][0]
    props = feature["properties"]
    assert feature["geometry"]["coordinates"] == [labels[0].lon, labels[0].lat]  # lon first
    assert props["label_type"] == "SurfaceProblem"
    assert props["severity"] in (1, 2, 3)
    assert (props["agree_count"], props["disagree_count"]) == (2, 1)
    assert [v["validator_type"] for v in props["validations"]] == ["AI"] * 3
    assert (props["pano_x"], props["pano_y"]) == (326, 293)
    assert props["pano_source"] == "aera"
    assert (props["aera_confidence"], props["aera_confidence_level"]) == (0.6, "medium")


def test_label_without_gps_has_null_geometry(labelled):
    pipeline, session = labelled
    label = pipeline.labeled.labels(session)[0].model_copy(update={"lat": None, "lon": None})
    assert sidewalk.to_feature(label)["geometry"] is None


def test_yolo_export(labelled, tmp_path):
    pipeline, session = labelled
    config = export_yolo(
        pipeline.raw.captures(session),
        pipeline.labeled.labels(session),
        pipeline.settings.data_dir,
        tmp_path,
    )
    assert "SurfaceProblem" in config.read_text()
    files = sorted((tmp_path / "labels").iterdir())
    assert len(files) == 3 and len(list((tmp_path / "images").iterdir())) == 3
    cls, cx, cy, w, h = files[0].read_text().split()
    assert int(cls) == CLASSES.index("SurfaceProblem")
    assert (float(cx), float(w)) == pytest.approx((0.51, 0.2), abs=1e-6)


def test_blur_changes_only_the_boxed_region():
    image = Image.effect_noise((200, 100), 80).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95)
    original = Image.open(io.BytesIO(buffer.getvalue())).convert("L")
    blurred = Image.open(
        io.BytesIO(privacy.blur(buffer.getvalue(), [[0.0, 0.0, 0.3, 1.0]]))
    ).convert("L")

    def contrast(img, box):
        values = list(img.crop(box).tobytes())
        mean = sum(values) / len(values)
        return sum((v - mean) ** 2 for v in values) / len(values)

    assert contrast(blurred, (0, 0, 50, 100)) < contrast(original, (0, 0, 50, 100)) / 10
    assert contrast(blurred, (120, 0, 200, 100)) > contrast(original, (120, 0, 200, 100)) / 2


class FakeRedactor:
    def redact(self, jpeg):
        return privacy.blur(jpeg, [[0, 0, 1, 1]]), []


def test_dataset_folder(labelled, tmp_path):
    pipeline, session = labelled
    files = build_dataset(
        pipeline,
        tmp_path,
        session,
        images="redacted",
        coordinate_decimals=3,
        redactor=FakeRedactor(),
    )
    assert sorted(p.name for p in files) == [
        "README.md",
        "captures.csv",
        "council_transcripts.jsonl",
        "frame_labels.jsonl",
        "images.zip",
        "labels.csv",
        "labels.geojson",
    ]
    captures = pipeline.raw.captures(session)
    with zipfile.ZipFile(tmp_path / "images.zip") as archive:
        assert sorted(archive.namelist()) == sorted(f"images/{c.id}.jpg" for c in captures)
        published = archive.read(f"images/{captures[0].id}.jpg")
    assert published != pipeline.image_bytes(captures[0])  # the blurred copy, not the original

    rows = list(csv.DictReader(open(tmp_path / "captures.csv")))
    assert rows[1]["latitude"] == "43.653"  # rounded to 3 decimals
    transcripts = (tmp_path / "council_transcripts.jsonl").read_text().splitlines()
    assert len(transcripts) == 3 and json.loads(transcripts[0])["experts"] == ["a", "b", "c"]
    frame = json.loads((tmp_path / "frame_labels.jsonl").read_text().splitlines()[0])
    assert frame["experts_reporting"] == 3 and frame["experts_missing"] == []
    assert frame["labels"][0]["confidence"] == 0.6
    assert frame["labels"][0]["votes"] == {"agree": 2, "disagree": 1, "unsure": 0, "experts": 3}
    readme = (tmp_path / "README.md").read_text()
    assert "| Labels accepted | 3 |" in readme
    assert "| SurfaceProblem | 3 |" in readme
    assert "rounded to 3 decimal places" in readme


def test_dataset_without_images_needs_no_redactor(labelled, tmp_path):
    pipeline, session = labelled
    files = build_dataset(pipeline, tmp_path, session, images="none")
    assert "images.zip" not in [p.name for p in files]


def test_kappa_over_stored_verdicts(labelled):
    pipeline, session = labelled
    # every candidate split 2 agree / 1 not: agreement is below chance, kappa = -0.5
    assert agreement_kappa(pipeline.labeled.verdicts(session)) == pytest.approx(-0.5)
    assert agreement_kappa([]) is None


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.ok = payload, status, status < 300
        self.content, self.text = b"x", json.dumps(payload)

    def json(self):
        return self._payload


class FakeZenodo:
    """Stands in for requests.Session and records what the client sends."""

    def __init__(self):
        self.calls, self.headers = [], {}

    def request(self, method, url, **kwargs):
        body = kwargs["data"].read() if "data" in kwargs else kwargs.get("json")
        self.calls.append((method, url, body))
        if url.endswith("/depositions"):
            return FakeResponse(
                {
                    "id": 7,
                    "links": {
                        "bucket": "https://sandbox.zenodo.org/api/files/B",
                        "html": "draft-url",
                    },
                    "metadata": {"prereserve_doi": {"doi": "10.5072/zenodo.7"}},
                },
                201,
            )
        if url.endswith("/actions/publish"):
            return FakeResponse(
                {"id": 7, "doi": "10.5072/zenodo.7", "links": {"record_html": "rec"}}
            )
        return FakeResponse({})


def zenodo_client(sandbox=True):
    client = zenodo.ZenodoClient("token", sandbox=sandbox)
    client._http = FakeZenodo()
    return client


def metadata():
    return zenodo.dataset_metadata("T", "D", [{"name": "Doe, Jane"}], keywords=["sidewalks"])


def test_zenodo_deposit_stays_a_draft_by_default(tmp_path):
    (tmp_path / "labels.csv").write_text("a,b\n")
    client = zenodo_client()
    deposit = client.deposit([tmp_path / "labels.csv"], metadata())
    methods = [(m, u.rsplit("/", 1)[-1]) for m, u, _ in client._http.calls]
    assert methods == [("POST", "depositions"), ("PUT", "labels.csv")]
    assert client._http.calls[0][2]["metadata"]["upload_type"] == "dataset"
    assert client._http.calls[1][2] == b"a,b\n"
    assert (deposit.published, deposit.doi, deposit.url) == (False, "10.5072/zenodo.7", "draft-url")


def test_zenodo_publishes_only_when_asked(tmp_path):
    (tmp_path / "f.txt").write_text("x")
    client = zenodo_client(sandbox=False)
    deposit = client.deposit([tmp_path / "f.txt"], metadata(), publish=True)
    assert (
        client._http.calls[-1][1] == "https://zenodo.org/api/deposit/depositions/7/actions/publish"
    )
    assert (deposit.published, deposit.url) == (True, "rec")


def test_zenodo_errors_are_raised_before_anything_is_sent(tmp_path):
    with pytest.raises(zenodo.ZenodoError, match="token"):
        zenodo.ZenodoClient("")
    client = zenodo_client()
    with pytest.raises(zenodo.ZenodoError, match="not found"):
        client.deposit([tmp_path / "missing.csv"], metadata())
    assert client._http.calls == []
    with pytest.raises(ValueError):
        zenodo.dataset_metadata("T", "D", [])


def test_email_report_and_send(labelled, monkeypatch):
    pipeline, session = labelled
    labels = pipeline.labeled.labels(session)
    body = emailer.report_html(labels, "Findings <Main St>")
    assert "Findings &lt;Main St&gt;" in body and "2 of 3" in body and "openstreetmap.org" in body

    sent = {}

    def post(url, json, headers, timeout):
        sent.update(url=url, json=json, headers=headers)
        return FakeResponse({}, 202)

    monkeypatch.setattr(emailer.requests, "post", post)
    emailer.send_report("key", "from@example.org", ["to@example.org"], "S", body)
    assert sent["json"]["personalizations"] == [{"to": [{"email": "to@example.org"}]}]
    assert sent["headers"] == {"Authorization": "Bearer key"}

    with pytest.raises(emailer.EmailError):
        emailer.send_report(None, None, ["to@example.org"], "S", body)
    monkeypatch.setattr(emailer.requests, "post", lambda *a, **k: FakeResponse({"e": 1}, 401))
    with pytest.raises(emailer.EmailError, match="401"):
        emailer.send_report("key", "from@example.org", ["to@example.org"], "S", body)


def test_cli_end_to_end_without_models(tmp_path, capsys, monkeypatch):
    for name in ("AERA_DATA_DIR", "ZENODO_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    data = ["--data-dir", str(tmp_path / "d")]
    assert cli.main([*data, "ingest", "synthetic"]) == 0
    assert cli.main([*data, "status"]) == 0
    assert cli.main([*data, "export", "sidewalk"]) == 0
    assert cli.main([*data, "export", "mapillary"]) == 0
    out = capsys.readouterr().out
    assert "5 frames stored, 5 with a GPS position" in out
    assert "5 of 5 frames prepared" in out and "nothing uploaded" in out
    assert (
        json.loads((tmp_path / "d/exports/sidewalk/labels.geojson").read_text())["features"] == []
    )

    args = [*data, "export", "zenodo", "--images", "none", "--title", "T", "--creator", "Doe, J"]
    assert cli.main(args) == 1
    assert "No Zenodo token" in capsys.readouterr().err
