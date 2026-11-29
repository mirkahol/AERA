# Architecture

AERA is a pipeline with four parts. Each maps to a box in the paper's diagram
and to one package in `src/aera/`.

| Diagram | Code | What it does |
|---|---|---|
| Robot, camera, GPS sensor | `aera.capture` | Frame sources yield `Frame(jpeg, captured_at, gps)`. `ingest()` stores them. |
| Raw DB | `aera.storage.RawDB` | SQLite: sessions and captures. Image files sit beside it under `frames/`. |
| Moderated Expert Council | `aera.council` | Experts assess, vote, and a moderator decides. |
| Labels, Labeled DB | `aera.storage.LabeledDB` | SQLite: one transcript per frame, plus its accepted labels. |
| Outputs | `aera.exporters` | Project Sidewalk format, dataset, Zenodo, Mapillary, email, YOLO. |

`aera.pipeline.Pipeline` wires them together and is what the `aera` command uses.

## Data directory

```
aera-data/
  raw.db                       sessions, captures
  labeled.db                   council_runs (transcripts), labels
  frames/<session>/<id>.jpg    original frames
  redacted/<session>/<id>.jpg  blurred copies, made on first export
  exports/                     everything the exporters write
```

A capture id is `<session>_<capture time in ms>`. The data directory is never
committed: it holds real street photos and GPS tracks.

## The council in detail

`Council.review(capture, jpeg)` returns a `Verdict`, the complete transcript.

**1. Assess.** Each `Expert.assess(image)` returns an `ExpertReport`: whether the
surface is usable, a scene line, and a list of `Observation`s (label type,
severity 1-3, box, description, tags, confidence). Experts run in parallel and
cannot see each other. An expert that fails or declines is recorded with its
error and left out of the expert count for that frame.

**2. Merge.** `consensus.build_candidates` groups observations into `Candidate`s.
Two observations are the same finding if they share a label type and their
boxes overlap (IoU at least 0.2, or one box's centre inside the other). One
expert can back a candidate only once. The candidate's box is the mean of its
boxes; its severity is the median, ties going to the higher level.

**3. Deliberate.** For each candidate, every expert who did not propose it gets
one `vote` call covering all such candidates: agree, disagree or unsure, with a
severity and a one-sentence reason. Voters see the claim and its box but not
how many experts made it. A missing or failed vote counts as unsure. Proposers
count as agreeing. If every expert proposed every candidate, this round makes
no calls.

**4. Moderate.** `Moderator.moderate` receives the image, the candidates with
anonymised expert descriptions, the tallies and the voters' comments, and
returns one decision per candidate: accept or reject, final label type and
severity, a description and a rationale. The moderator cannot add findings.
Where its decision differs from the majority vote, the candidate id is added to
`Verdict.overrides`. If the moderator fails, or none is configured, a candidate
is accepted when the share of experts agreeing exceeds `quorum` (default 0.5).

Every accepted candidate becomes a `Label` carrying `agree_count`,
`disagree_count`, `unsure_count`, `n_experts` and `agreement`.

### Confidence, and frames where an expert is missing

The council size is not fixed per frame. If an expert fails or declines, the
others still label the frame, and the label says how many took part. To keep a
thin council from looking as sure as a full one, every label has a
`confidence`:

```
confidence = (agree + 0.5 * unsure + 1) / (experts_reporting + 2)
```

This is Laplace's rule of succession with an "unsure" vote counted as half.

| Votes | Confidence | Level |
|---|---|---|
| 3 of 3 agree | 0.80 | high |
| 2 of 2 agree | 0.75 | high |
| 1 of 1 agrees | 0.67 | medium |
| 2 of 3 agree, 1 unsure | 0.70 | medium |
| 2 of 3 agree, 1 disagrees | 0.60 | medium |
| 1 of 3 agrees, 2 disagree | 0.40 | low |

Confidence comes from the votes alone, so it can be recomputed from the
transcript. The moderator's accept or reject is kept separately.

`Verdict.frame_labels()` gives one record per frame with every label and its
confidence. A frame can have several labels, including two label types on the
same spot when experts read it differently. Rejected candidates are included
with `"status": "rejected"`, so a study can apply its own threshold:

```json
{
  "capture_id": "walk_1792352144590",
  "experts_on_council": 3,
  "experts_reporting": 3,
  "experts_missing": [],
  "labels": [
    {"status": "accepted", "label_type": "SurfaceProblem", "severity": 1,
     "confidence": 0.7, "confidence_level": "medium",
     "votes": {"agree": 2, "disagree": 0, "unsure": 1, "experts": 3},
     "box": [0.52, 0.41, 0.63, 0.54], "description": "...",
     "decided_by": "moderator", "rationale": "..."}
  ]
}
```

### Cost per frame

With `n` experts: `n` assessment calls, up to `n` voting calls (none when the
frame is clean or the experts all reported the same things), and one moderator
call when there is at least one candidate.

### Ablations

All from settings, no code changes:

| Condition | Setting |
|---|---|
| Single model | `AERA_COUNCIL_MODELS=<one model>`, `AERA_MODERATOR_MODEL=none` |
| Vote only, no deliberation | `AERA_DELIBERATE=false`, `AERA_MODERATOR_MODEL=none` |
| Deliberation, majority decides | `AERA_MODERATOR_MODEL=none` |
| Full council | defaults |

Use a separate `AERA_DATA_DIR` per condition (after ingesting the same frames)
so transcripts are not overwritten.

## Positions

A frame's position comes from, in order: a GPX track covering its timestamp
(`--gpx`, interpolated between track points, with heading from the direction of
travel), then the fix the source attached to the frame (EXIF or the robot's
capture record). `gps_source` and `gps_accuracy_m` record which was used.

A label's position is the camera's position. Locating the defect itself would
need depth or a second view, which a single forward camera does not give.

## Extending

- **New model provider:** implement `Expert` (and optionally `Moderator`).
- **New frame source:** implement `FrameSource`. The onboard robot capture will
  be one of these.
- **New output:** read `LabeledDB.labels()` and `RawDB.captures()`; see
  `exporters/sidewalk.py` for the smallest example.
