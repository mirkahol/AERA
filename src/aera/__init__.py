"""AERA: accessibility labels for sidewalk imagery from a moderated council of models.

The pipeline follows the paper's architecture::

    frame source -> Raw DB -> Moderated Expert Council -> labels -> Labeled DB -> exporters

Typical use::

    from aera import Pipeline, Settings
    from aera.capture import ImageFolderSource

    pipeline = Pipeline(Settings.from_env())
    session = pipeline.ingest(ImageFolderSource("walk-photos/"))
    pipeline.label(session_id=session)
"""

from aera.config import Settings
from aera.pipeline import Pipeline
from aera.schema import Capture, GpsFix, Label, LabelType, Verdict

__version__ = "0.1.0"

__all__ = [
    "Capture",
    "GpsFix",
    "Label",
    "LabelType",
    "Pipeline",
    "Settings",
    "Verdict",
    "__version__",
]
