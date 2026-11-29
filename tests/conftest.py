from __future__ import annotations

import pytest

from aera.capture import SyntheticSource
from aera.config import Settings
from aera.council import Council, ScriptedExpert
from aera.pipeline import Pipeline
from aera.schema import ExpertReport


def report(*observations: dict, usable: bool = True) -> ExpertReport:
    """An expert report; each observation needs only the fields a test cares about."""
    filled = [
        {
            "label_type": "SurfaceProblem",
            "severity": 2,
            "box": [0.4, 0.5, 0.6, 0.7],
            "description": "lip between slabs",
            "tags": [],
            "confidence": "medium",
            **o,
        }
        for o in observations
    ]
    return ExpertReport.model_validate(
        {"usable": usable, "scene": "sidewalk", "observations": filled}
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data", moderator_model=None)


@pytest.fixture
def pipeline(settings) -> Pipeline:
    """A pipeline whose council is two experts who see a lip and one who sees nothing."""
    council = Council(
        experts=[
            ScriptedExpert("a", report({"tags": ["height difference"]})),
            ScriptedExpert("b", report({"box": [0.42, 0.52, 0.62, 0.72], "severity": 3})),
            ScriptedExpert("c", report(), stance="disagree"),
        ]
    )
    return Pipeline(settings, council=council)


@pytest.fixture
def labelled(pipeline) -> tuple[Pipeline, str]:
    session = pipeline.ingest(SyntheticSource(count=3))
    pipeline.label(session)
    return pipeline, session
