# Contributing

Thanks for your interest in AERA. Issues and pull requests are welcome.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest
ruff check . && ruff format --check .
```

The test suite runs offline with scripted experts, so no API key is needed.

## Ground rules

- **No survey data in the repository.** Street photos and GPS tracks show real
  people and places. Keep them in `aera-data/` (git-ignored) and publish them
  through the exporters, which blur images first.
- **No secrets.** Keys go in `.env`, which is git-ignored.
- Add a test for any change to the consensus rule (`aera/council/consensus.py`)
  or to an export format, since published results depend on both.
- Changes to the council prompts (`aera/council/prompts.py`) change the labels.
  Say so in the pull request and note it in `CHANGELOG.md`.

## Adding a model provider

Implement the `Expert` protocol (`assess` and `vote`) from
`aera/council/experts.py`, return the same Pydantic types, and pass your expert
to `Council(experts=[...])`. `ScriptedExpert` in the same file is a minimal example.

## Adding a frame source

Implement `FrameSource` from `aera/capture/sources.py`: a `name` and a
`frames()` generator yielding `Frame(jpeg, captured_at, gps)`.
