"""Runtime settings, read from the environment (and a ``.env`` file if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

#: Council members used when ``AERA_COUNCIL_MODELS`` is not set: three tiers of one
#: model family, so disagreement between them reflects capability, not vendor.
DEFAULT_COUNCIL_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
DEFAULT_MODERATOR_MODEL = "claude-opus-5-5"

#: USD per million tokens (input, output), used only for the cost estimate in reports.
PRICING = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Everything the pipeline needs to know about its surroundings."""

    data_dir: Path = Path("aera-data")
    council_models: tuple[str, ...] = DEFAULT_COUNCIL_MODELS
    moderator_model: str | None = DEFAULT_MODERATOR_MODEL
    effort: str = "medium"
    deliberate: bool = True
    quorum: float = 0.5

    zenodo_token: str | None = field(default=None, repr=False)
    zenodo_sandbox: bool = True
    mapillary_user_name: str | None = None
    sendgrid_api_key: str | None = field(default=None, repr=False)
    sendgrid_from_email: str | None = None
    sendgrid_from_name: str = "AERA"

    @classmethod
    def from_env(cls, env_file: str | os.PathLike[str] | None = None) -> Settings:
        """Build settings from environment variables, loading ``.env`` first.

        Variables already set in the environment win over the file.
        """
        load_dotenv(env_file or find_dotenv(usecwd=True))
        env = os.environ
        models = tuple(
            m.strip() for m in env.get("AERA_COUNCIL_MODELS", "").split(",") if m.strip()
        )
        moderator = env.get("AERA_MODERATOR_MODEL", DEFAULT_MODERATOR_MODEL).strip()
        return cls(
            data_dir=Path(env.get("AERA_DATA_DIR", "aera-data")),
            council_models=models or DEFAULT_COUNCIL_MODELS,
            moderator_model=None if moderator.lower() in {"", "none", "off"} else moderator,
            effort=env.get("AERA_EFFORT", "medium"),
            deliberate=_flag("AERA_DELIBERATE", True),
            quorum=float(env.get("AERA_QUORUM", "0.5")),
            zenodo_token=env.get("ZENODO_TOKEN") or None,
            zenodo_sandbox=_flag("ZENODO_SANDBOX", True),
            mapillary_user_name=env.get("MAPILLARY_USER_NAME") or None,
            sendgrid_api_key=env.get("SENDGRID_API_KEY") or None,
            sendgrid_from_email=env.get("SENDGRID_FROM_EMAIL") or None,
            sendgrid_from_name=env.get("SENDGRID_FROM_NAME", "AERA"),
        )

    @property
    def raw_db_path(self) -> Path:
        return self.data_dir / "raw.db"

    @property
    def labeled_db_path(self) -> Path:
        return self.data_dir / "labeled.db"

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def redacted_dir(self) -> Path:
        return self.data_dir / "redacted"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD cost of a call, or ``None`` for a model with no known price."""
    rates = PRICING.get(model)
    if rates is None:
        return None
    return input_tokens / 1e6 * rates[0] + output_tokens / 1e6 * rates[1]
