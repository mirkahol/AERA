# AERA

**Sidewalk accessibility labels from a moderated council of vision-language models.**

[![CI](https://github.com/mirkahol/AERA/actions/workflows/ci.yml/badge.svg)](https://github.com/mirkahol/AERA/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Dataset DOI](https://img.shields.io/badge/dataset%20DOI-10.5281%2Fzenodo.24642600-blue.svg)](https://doi.org/10.5281/zenodo.24642600)

AERA is a survey robot that walks sidewalks and photographs the path ahead. This
library takes those frames, has several models examine each one independently,
lets them vote on each other's findings, and has a moderator decide which
findings become labels. The labels use [Project Sidewalk](https://projectsidewalk.org)'s
label types and severity scale, and can be published as an open dataset on
Zenodo and as open street-level imagery on Mapillary.

The same pipeline runs on a folder of phone photos or a video, so it can be used
and evaluated without a robot.

## Dataset

A first survey processed with this library is published on Zenodo: 15 frames
from a sidewalk walk in Oshawa, Ontario (October 2026), with 16 council labels,
the full council transcripts and the blurred images.

**DOI: [10.5281/zenodo.24642600](https://doi.org/10.5281/zenodo.24642600)**

The same frames are on Mapillary as open street-level imagery.

## How it works

```mermaid
flowchart LR
    robot[Robot camera + GPS] --> raw[(Raw DB)]
    photos[Photo folder / video] --> raw
    raw --> council
    robot -. live mode .-> council
    subgraph council [Moderated Expert Council]
        direction TB
        e1[Expert 1] --> merge[Merge into candidates]
        e2[Expert 2] --> merge
        e3[Expert n] --> merge
        merge --> vote[Experts vote on what they missed]
        vote --> mod[Moderator decides]
    end
    council --> labeled[(Labeled DB)]
    labeled --> zenodo[Zenodo dataset + DOI]
    labeled --> sidewalk[Project Sidewalk format]
    labeled --> email[Email report]
    labeled --> yolo[YOLO training set]
    raw --> mapillary[Mapillary imagery]
```

For each frame the council runs three stages:

1. **Assess.** Every expert reports on the image alone, in parallel.
2. **Deliberate.** Reports are merged into candidate findings (same label type,
   overlapping boxes). A candidate that some experts did not report goes back to
   those experts, who vote *agree*, *disagree* or *unsure*. They are not told how
   many colleagues reported it.
3. **Moderate.** A moderator sees the image, the candidates and the votes, and
   decides which become labels. It can overrule the majority; every override is
   recorded. With no moderator configured, a majority vote decides.

Every label carries a **confidence** from 0 to 1, computed from the votes. It
rises with the share of experts agreeing and with how many experts examined the
frame: a finding from one expert alone scores 0.67, two of two 0.75, three of
three 0.80. If an expert cannot report on a frame, the others still label it and
the confidence reflects the smaller council. A frame can have any number of
labels, each with its own confidence.

The full transcript of every stage is stored, so agreement statistics and
ablations (no deliberation, no moderator, fewer experts) can be computed from
the same data.

## Install

```bash
git clone https://github.com/mirkahol/AERA.git
cd AERA
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env    # then add your API key
```

Optional extras: `pip install -e '.[video]'` for video files,
`'.[mapillary]'` for Mapillary upload, `'.[dev]'` for tests.

## Quick start

```bash
# 1. Store frames in the Raw DB (a folder of geotagged photos, or a robot survey run)
aera ingest folder path/to/photos
aera ingest run path/to/survey-run --gpx walk.gpx

# 2. Run the council over them
aera label --limit 5        # try a few frames first
aera label

# 3. See what was found
aera status

# 4. Export
aera export sidewalk        # GeoJSON + CSV, Project Sidewalk field names
aera export dataset         # dataset folder with blurred images
```

`aera ingest ... --live` sends each frame to the council as it arrives instead
of waiting for `aera label`.

The same from Python:

```python
from aera import Pipeline, Settings
from aera.capture import GpsTrack, ImageFolderSource

pipeline = Pipeline(Settings.from_env())
session = pipeline.ingest(ImageFolderSource("photos/"), track=GpsTrack.from_gpx("walk.gpx"))

for verdict in pipeline.label(session):
    for label in verdict.labels:
        print(
            label.label_type,
            label.severity,
            f"{label.agree_count}/{label.n_experts}",
            label.description,
        )
```

## Configuration

Settings come from environment variables or a `.env` file (see [`.env.example`](.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | | Key for the council models |
| `AERA_DATA_DIR` | `aera-data` | Where the databases and frames are kept |
| `AERA_COUNCIL_MODELS` | `claude-opus-5-5,claude-sonnet-5-5,claude-haiku-5-5` | The experts, comma-separated |
| `AERA_MODERATOR_MODEL` | `claude-opus-5-5` | The moderator; `none` for majority vote |
| `AERA_DELIBERATE` | `true` | Run the voting round |
| `AERA_QUORUM` | `0.5` | Share of experts that must be exceeded for a majority |
| `AERA_EFFORT` | `medium` | Reasoning effort for every model call |
| `ZENODO_TOKEN`, `ZENODO_SANDBOX` | sandbox on | Zenodo deposit |
| `MAPILLARY_USER_NAME` | | Mapillary upload |
| `SENDGRID_API_KEY`, `SENDGRID_FROM_EMAIL`, `SENDGRID_FROM_NAME` | | Email reports |

The council is not tied to one vendor. Anything that implements the two small
protocols in [`aera/council/experts.py`](src/aera/council/experts.py) can be an
expert or a moderator:

```python
from aera.council import ClaudeExpert, ClaudeModerator, Council

council = Council(
    experts=[ClaudeExpert("claude-opus-5-5"), ClaudeExpert("claude-haiku-5-5"), MyOwnExpert()],
    moderator=ClaudeModerator("claude-opus-5-5"),
)
pipeline = Pipeline(settings, council=council)
```

## Publishing

### Zenodo (dataset with a DOI)

```bash
aera export zenodo \
  --title "AERA sidewalk accessibility survey, Oshawa, October 2026" \
  --creator "Family, Given; Affiliation; 0000-0000-0000-0000"
```

This builds the dataset folder (labels, frame table, full council transcripts,
images, and a README datasheet) and uploads it as a **draft on Zenodo's sandbox**.
Nothing is public until you choose:

- `--production` uses zenodo.org instead of the test server.
- `--publish` publishes the record. **This is permanent**: a published Zenodo
  record and its DOI cannot be deleted.

Create a token at Zenodo under *Applications → Personal access tokens* with the
`deposit:write` and `deposit:actions` scopes. The sandbox is a separate site
with its own account and token.

### Mapillary (open street-level imagery)

```bash
pip install -e '.[mapillary]'
mapillary_tools authenticate --user_name YOUR_USER     # once per machine
aera export mapillary                                   # prepares a folder, sends nothing
aera export mapillary --upload --user-name YOUR_USER    # uploads
```

Frames are copied with GPS position and capture time written to EXIF, then
handed to Mapillary's own uploader. Frames with no GPS position are skipped.

`authenticate` asks for your Mapillary email and password (typing the password
shows nothing on screen). `--user_name` is the name the login is saved under on
this machine; use the same name for `--user-name` or `MAPILLARY_USER_NAME`.
Uploaded imagery is public and appears on the map after Mapillary has processed it.

### Project Sidewalk format

`aera export sidewalk` writes GeoJSON with the same field names as Project
Sidewalk's raw-labels API (`label_type`, `severity`, `tags`, `agree_count`, ...).
Project Sidewalk's public API is read-only, so AERA does not submit to it; the
export is for comparison and for contribution by arrangement with their team.

### Email

`aera export email --to office@example.org` sends an HTML findings report with
the labels attached as CSV, through SendGrid. Add `--print` to preview it.

## Privacy

Street-level photos show people, vehicles and homes.

- `aera export dataset` and `aera export zenodo` blur faces, licence plates and
  house numbers before images leave your machine (`--images redacted`, the
  default). Detection is done by a vision model and **can miss things**: look
  through `images.zip` before publishing.
- `--round-coordinates 4` publishes positions to about 10 m, for surveys that
  start or end at a private address.
- Mapillary blurs faces and plates on its side after upload.
- `--images none` publishes labels and transcripts without any imagery.

## What the labels are, and are not

Labels come from models reading single photos from a low, wide-angle camera.
Nothing is measured, so a label is a place worth inspecting, not a finding of
non-compliance with any standard. A label's coordinates are where the camera
was, not where the defect is.

## Project status

| Part | Status |
|---|---|
| Raw DB, Labeled DB | Implemented (SQLite) |
| Sources: photo folder, robot survey run, video, synthetic | Implemented |
| Moderated Expert Council (Claude models) | Implemented |
| Live mode | Implemented for any frame source |
| Exports: Project Sidewalk format, dataset, Zenodo, Mapillary, email, YOLO set | Implemented |
| Onboard robot capture (camera at 10 frames/second + GPS sensor) | Planned |
| Experts from other model providers | Planned (interface is in place) |
| Web portal, MCP server | Planned |
| Custom YOLO detector trained on council labels | Future work |

## Development

```bash
pip install -e '.[dev]'
pytest          # runs offline; no API key needed
ruff check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/architecture.md](docs/architecture.md).

## Citing

If you use AERA in research, please cite it using [`CITATION.cff`](CITATION.cff).
If you use the published survey data, cite the dataset:

> Kahol, M. (2026). AERA sidewalk accessibility survey, Oshawa, October 2026
> [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24642600

AERA's label taxonomy is Project Sidewalk's; please also cite:

> Saha, M., et al. (2019). Project Sidewalk: A Web-based Crowdsourcing Tool for
> Collecting Sidewalk Accessibility Data at Scale. *CHI 2019*.
> https://doi.org/10.1145/3290605.3300292

## License

[MIT](LICENSE)
