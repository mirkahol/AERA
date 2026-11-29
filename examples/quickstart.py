"""Run the whole pipeline offline, with scripted experts instead of real models.

    python examples/quickstart.py

Swap `council=` for nothing to use the Claude council configured in .env.
"""

from pathlib import Path
from tempfile import mkdtemp

from aera import Pipeline, Settings
from aera.capture import SyntheticSource
from aera.council import Council, ScriptedExpert
from aera.exporters import sidewalk
from aera.schema import ExpertReport


def report(*observations: dict) -> ExpertReport:
    return ExpertReport.model_validate(
        {"usable": True, "scene": "sidewalk", "observations": list(observations)}
    )


lip = {
    "label_type": "SurfaceProblem",
    "severity": 2,
    "box": [0.40, 0.55, 0.62, 0.70],
    "description": "Raised edge between two slabs across the full width of the path.",
    "tags": ["height difference"],
    "confidence": "medium",
}

council = Council(
    experts=[
        ScriptedExpert("expert-a", report(lip)),
        ScriptedExpert("expert-b", report({**lip, "severity": 3})),
        ScriptedExpert("expert-c", report(), stance="disagree"),
    ]
)

data_dir = Path(mkdtemp(prefix="aera-demo-"))
pipeline = Pipeline(Settings(data_dir=data_dir, moderator_model=None), council=council)

session = pipeline.ingest(SyntheticSource(count=3))
for verdict in pipeline.label(session):
    for label in verdict.labels:
        print(
            f"{label.capture_id}: {label.label_type} severity {label.severity}, "
            f"{label.agree_count} of {label.n_experts} experts agree"
        )

captures = {c.id: c for c in pipeline.raw.captures(session)}
out = sidewalk.write_geojson(
    data_dir / "labels.geojson", pipeline.labeled.labels(session), captures
)
print(f"wrote {out}")
