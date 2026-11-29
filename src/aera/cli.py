"""The ``aera`` command line."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from aera import __version__
from aera.capture import GpsTrack, ImageFolderSource, SurveyRunSource, SyntheticSource, VideoSource
from aera.config import Settings, estimate_cost
from aera.pipeline import Pipeline
from aera.schema import Capture, Verdict


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = Settings.from_env()
    if args.data_dir:
        settings = Settings(**{**settings.__dict__, "data_dir": Path(args.data_dir)})
    try:
        return args.run(args, Pipeline(settings)) or 0
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aera", description="Sidewalk accessibility labels from a moderated model council."
    )
    parser.add_argument("--version", action="version", version=f"aera {__version__}")
    parser.add_argument("--data-dir", help="where the databases and frames live (AERA_DATA_DIR)")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="store frames from a source in the Raw DB")
    ingest.add_argument("kind", choices=["folder", "run", "video", "synthetic"])
    ingest.add_argument("path", nargs="?", help="folder, survey run folder or video file")
    ingest.add_argument("--gpx", action="append", default=[], help="GPX track(s) for positions")
    ingest.add_argument("--session", help="session id (default: generated)")
    ingest.add_argument("--fps", type=float, default=1.0, help="video: frames kept per second")
    ingest.add_argument("--start", help="video: recording start time, ISO 8601")
    ingest.add_argument("--live", action="store_true", help="send each frame to the council now")
    ingest.set_defaults(run=_ingest)

    label = commands.add_parser("label", help="run the council over stored frames")
    label.add_argument("--session")
    label.add_argument("--limit", type=int, help="review at most this many frames")
    label.add_argument("--force", action="store_true", help="review frames again")
    label.set_defaults(run=_label)

    status = commands.add_parser("status", help="show what is stored")
    status.set_defaults(run=_status)

    export = commands.add_parser("export", help="send labels and frames somewhere")
    targets = export.add_subparsers(dest="target", required=True)

    def target(name: str, help: str, run) -> argparse.ArgumentParser:
        sub = targets.add_parser(name, help=help)
        sub.add_argument("--session")
        sub.set_defaults(run=run)
        return sub

    side = target("sidewalk", "GeoJSON and CSV in Project Sidewalk's field names", _sidewalk)
    side.add_argument("--out", help="output folder (default: <data>/exports/sidewalk)")

    yolo = target("yolo", "YOLO training set", _yolo)
    yolo.add_argument("--out", help="output folder (default: <data>/exports/yolo)")

    for name, help, run in (
        ("dataset", "build the dataset folder without depositing it", _dataset),
        ("zenodo", "build the dataset and deposit it on Zenodo", _zenodo),
    ):
        sub = target(name, help, run)
        sub.add_argument("--out", help="output folder (default: <data>/exports/dataset)")
        sub.add_argument(
            "--images",
            choices=["redacted", "original", "none"],
            default="redacted",
            help="redacted blurs faces, plates and house numbers first (default)",
        )
        sub.add_argument(
            "--round-coordinates", type=int, metavar="N", help="publish positions to N decimals"
        )
    zen = targets.choices["zenodo"]
    zen.add_argument("--title", required=True)
    zen.add_argument("--description", help="defaults to the dataset's README")
    zen.add_argument(
        "--creator",
        action="append",
        required=True,
        metavar="'Family, Given[; affiliation[; ORCID]]'",
    )
    zen.add_argument("--keyword", action="append", default=[])
    zen.add_argument("--license", default="cc-by-4.0")
    zen.add_argument("--dataset-version", default="1.0.0")
    zen.add_argument("--production", action="store_true", help="use zenodo.org, not the sandbox")
    zen.add_argument(
        "--publish", action="store_true", help="publish the record (permanent) instead of a draft"
    )

    mapillary = target("mapillary", "upload frames to Mapillary", _mapillary)
    mapillary.add_argument("--out", help="staging folder (default: <data>/exports/mapillary)")
    mapillary.add_argument("--user-name", help="Mapillary user (MAPILLARY_USER_NAME)")
    mapillary.add_argument("--organization-key")
    mapillary.add_argument(
        "--upload", action="store_true", help="upload; without this the folder is only prepared"
    )

    email = target("email", "email a findings report through SendGrid", _email)
    email.add_argument("--to", action="append", required=True)
    email.add_argument("--subject", default="Sidewalk accessibility findings")
    email.add_argument("--intro", default="")
    email.add_argument("--min-severity", type=int, default=1, choices=[1, 2, 3])
    email.add_argument("--print", action="store_true", help="print the report; send nothing")
    return parser


# --------------------------------------------------------------------------- commands


def _describe(verdict: Verdict) -> str:
    failed = [o.expert for o in verdict.opinions if o.report is None]
    text = (
        f"{verdict.n_experts} experts, {len(verdict.candidates)} candidates, "
        f"{len(verdict.labels)} labels"
    )
    if verdict.overrides:
        text += f", {len(verdict.overrides)} moderator override(s)"
    if failed:
        text += f" (no report from: {', '.join(failed)})"
    if verdict.moderator_error:
        text += " (moderator failed; majority vote used)"
    return text


def _on_verdict(capture: Capture, verdict: Verdict) -> None:
    print(f"  {capture.id}: {_describe(verdict)}")
    for label in verdict.labels:
        print(
            f"      {label.label_type} severity {label.severity} "
            f"[confidence {label.confidence:.2f} {label.confidence_level}, "
            f"{label.agree_count}/{label.n_experts} agree] {label.description}"
        )


def _ingest(args, pipeline: Pipeline) -> int:
    if args.kind != "synthetic" and not args.path:
        raise ValueError(f"ingest {args.kind} needs a path")
    if args.kind == "folder":
        source = ImageFolderSource(args.path)
    elif args.kind == "run":
        source = SurveyRunSource(args.path)
    elif args.kind == "video":
        if not args.start:
            raise ValueError("ingest video needs --start (when recording began)")
        source = VideoSource(args.path, datetime.fromisoformat(args.start).astimezone(), args.fps)
    else:
        source = SyntheticSource()
    track = GpsTrack.from_gpx(*args.gpx) if args.gpx else None

    stored = []
    session = pipeline.ingest(
        source,
        track=track,
        session_id=args.session,
        live=args.live,
        on_capture=stored.append,
        on_verdict=_on_verdict,
    )
    if session is None:
        print("no frames found")
        return 1
    located = sum(1 for c in stored if c.gps)
    print(f"session {session}: {len(stored)} frames stored, {located} with a GPS position")
    return 0


def _label(args, pipeline: Pipeline) -> int:
    council = pipeline.council
    chair = council.moderator.model if council.moderator else "none (majority vote)"
    print(f"council: {', '.join(e.name for e in council.experts)}; moderator: {chair}")
    verdicts = pipeline.label(args.session, args.limit, args.force, on_verdict=_on_verdict)
    if not verdicts:
        print("nothing to review (use --force to review frames again)")
        return 0
    cost, known = 0.0, True
    for verdict in verdicts:
        for model, usage in verdict.usage_by_model().items():
            dollars = estimate_cost(model, usage.input_tokens, usage.output_tokens)
            known = known and dollars is not None
            cost += dollars or 0.0
    labels = sum(len(v.labels) for v in verdicts)
    print(
        f"reviewed {len(verdicts)} frames, {labels} labels"
        + (f", estimated cost ${cost:.2f}" if known else "")
    )
    return 0


def _status(args, pipeline: Pipeline) -> int:
    sessions = pipeline.raw.sessions()
    if not sessions:
        print(f"no data in {pipeline.settings.data_dir}")
        return 0
    for session in sessions:
        verdicts = pipeline.labeled.verdicts(session["id"])
        labels = pipeline.labeled.labels(session["id"])
        print(
            f"{session['id']}  ({session['source']})\n"
            f"    frames {session['captures']}, with GPS {session['with_gps']}, "
            f"reviewed {len(verdicts)}, labels {len(labels)}"
        )
        for name, count in sorted(Counter(label.label_type for label in labels).items()):
            print(f"      {name}: {count}")
    return 0


def _out(args, pipeline: Pipeline, name: str) -> Path:
    return Path(args.out) if args.out else pipeline.settings.exports_dir / name


def _sidewalk(args, pipeline: Pipeline) -> int:
    from aera.exporters import sidewalk

    out = _out(args, pipeline, "sidewalk")
    labels = pipeline.labeled.labels(args.session)
    captures = {c.id: c for c in pipeline.raw.captures(args.session)}
    print(sidewalk.write_geojson(out / "labels.geojson", labels, captures))
    print(sidewalk.write_csv(out / "labels.csv", labels))
    print(f"{len(labels)} labels written")
    return 0


def _yolo(args, pipeline: Pipeline) -> int:
    from aera.exporters.yolo import export_yolo

    reviewed = [v.capture_id for v in pipeline.labeled.verdicts(args.session)]
    config = export_yolo(
        pipeline.raw.captures(args.session),
        pipeline.labeled.labels(args.session),
        pipeline.settings.data_dir,
        _out(args, pipeline, "yolo"),
        reviewed=reviewed,
    )
    print(f"{config} ({len(reviewed)} reviewed frames)")
    return 0


def _build(args, pipeline: Pipeline) -> list[Path]:
    from aera.exporters.dataset import build_dataset

    if args.images == "redacted":
        print("blurring faces, licence plates and house numbers (one model call per new frame)")
    files = build_dataset(
        pipeline,
        _out(args, pipeline, "dataset"),
        session_id=args.session,
        images=args.images,
        coordinate_decimals=args.round_coordinates,
    )
    for path in files:
        print(f"  {path}")
    return files


def _dataset(args, pipeline: Pipeline) -> int:
    _build(args, pipeline)
    return 0


def _zenodo(args, pipeline: Pipeline) -> int:
    from aera.exporters.zenodo import ZenodoClient, dataset_metadata

    settings = pipeline.settings
    sandbox = not args.production
    client = ZenodoClient(settings.zenodo_token or "", sandbox=sandbox)
    creators = []
    for text in args.creator:
        parts = [p.strip() for p in text.split(";")]
        creator = {"name": parts[0]}
        if len(parts) > 1 and parts[1]:
            creator["affiliation"] = parts[1]
        if len(parts) > 2 and parts[2]:
            creator["orcid"] = parts[2]
        creators.append(creator)

    files = _build(args, pipeline)
    description = args.description or (
        "Sidewalk accessibility labels assigned by a moderated council of vision-language "
        "models to street-level frames collected by the AERA survey robot. Labels use the "
        "Project Sidewalk label types and severity scale. See README.md in the files for "
        "the method, counts and limits."
    )
    metadata = dataset_metadata(
        title=args.title,
        description=description,
        creators=creators,
        keywords=args.keyword or ["accessibility", "sidewalks", "curb ramps", "AERA"],
        license=args.license,
        version=args.dataset_version,
    )
    deposit = client.deposit(files, metadata, publish=args.publish)
    where = "sandbox.zenodo.org (test server)" if deposit.sandbox else "zenodo.org"
    state = "PUBLISHED" if deposit.published else "saved as a draft (not public)"
    print(f"{state} on {where}: {deposit.url}")
    if deposit.doi:
        print(f"DOI {'' if deposit.published else 'reserved: '}{deposit.doi}")
    if not deposit.published:
        print("review the draft in the browser, then publish there or rerun with --publish")
    return 0


def _mapillary(args, pipeline: Pipeline) -> int:
    from aera.exporters import mapillary

    out = _out(args, pipeline, "mapillary")
    captures = pipeline.raw.captures(args.session)
    written = mapillary.prepare(captures, pipeline.settings.data_dir, out)
    print(
        f"{len(written)} of {len(captures)} frames prepared in {out} (frames without GPS skipped)"
    )
    if not written:
        return 1
    if not args.upload:
        print("nothing uploaded; rerun with --upload to send them to Mapillary")
        return 0
    user = args.user_name or pipeline.settings.mapillary_user_name
    result = mapillary.upload(out, user or "", args.organization_key)
    print(result.stdout[-2000:] or "uploaded")
    return 0


def _email(args, pipeline: Pipeline) -> int:
    from aera.exporters import emailer, sidewalk

    settings = pipeline.settings
    labels = pipeline.labeled.labels(args.session, min_severity=args.min_severity)
    if not labels:
        print("no labels to report")
        return 1
    body = emailer.report_html(labels, args.subject, args.intro)
    if args.print:
        print(body)
        return 0
    attachment = sidewalk.write_csv(settings.exports_dir / "email" / "labels.csv", labels)
    emailer.send_report(
        settings.sendgrid_api_key,
        settings.sendgrid_from_email,
        args.to,
        args.subject,
        body,
        from_name=settings.sendgrid_from_name,
        attachments=[attachment],
    )
    print(f"report with {len(labels)} labels sent to {', '.join(args.to)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
