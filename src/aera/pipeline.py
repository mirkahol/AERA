"""The pipeline: frame source -> Raw DB -> council -> Labeled DB."""

from __future__ import annotations

from collections.abc import Callable

from aera.capture.gps import GpsTrack
from aera.capture.ingest import ingest
from aera.capture.sources import FrameSource
from aera.config import Settings
from aera.council import ClaudeExpert, ClaudeModerator, Council
from aera.schema import Capture, Verdict
from aera.storage import LabeledDB, RawDB


class Pipeline:
    """Ties the stores and the council together.

    Pass your own ``council`` to use other experts; otherwise one is built from
    ``settings`` the first time it is needed, so ingestion works without an API key.
    """

    def __init__(self, settings: Settings | None = None, council: Council | None = None):
        self.settings = settings or Settings.from_env()
        self.raw = RawDB(self.settings.raw_db_path)
        self.labeled = LabeledDB(self.settings.labeled_db_path)
        self._council = council

    @property
    def council(self) -> Council:
        if self._council is None:
            s = self.settings
            moderator = (
                ClaudeModerator(s.moderator_model, effort=s.effort) if s.moderator_model else None
            )
            self._council = Council(
                experts=[ClaudeExpert(model, effort=s.effort) for model in s.council_models],
                moderator=moderator,
                deliberate=s.deliberate,
                quorum=s.quorum,
            )
        return self._council

    def image_bytes(self, capture: Capture) -> bytes:
        return (self.settings.data_dir / capture.image_path).read_bytes()

    def ingest(
        self,
        source: FrameSource,
        track: GpsTrack | None = None,
        session_id: str | None = None,
        live: bool = False,
        on_capture: Callable[[Capture], None] | None = None,
        on_verdict: Callable[[Capture, Verdict], None] | None = None,
    ) -> str | None:
        """Store every frame from ``source``; returns the session id (None if empty).

        With ``live=True`` each frame goes to the council as soon as it is stored
        (the dashed "live mode" path), instead of waiting for :meth:`label`.
        """
        session = None
        for capture in ingest(source, self.raw, self.settings.data_dir, session_id, track):
            session = capture.session_id
            if on_capture:
                on_capture(capture)
            if live:
                verdict = self.review(capture)
                if on_verdict:
                    on_verdict(capture, verdict)
        return session

    def review(self, capture: Capture) -> Verdict:
        """Run the council on one stored frame and save the result."""
        verdict = self.council.review(capture, self.image_bytes(capture))
        self.labeled.save_verdict(verdict)
        return verdict

    def label(
        self,
        session_id: str | None = None,
        limit: int | None = None,
        force: bool = False,
        on_verdict: Callable[[Capture, Verdict], None] | None = None,
    ) -> list[Verdict]:
        """Run the council over stored frames that have not been reviewed yet."""
        pending = [
            c for c in self.raw.captures(session_id) if force or not self.labeled.has_run(c.id)
        ]
        verdicts = []
        for capture in pending[:limit]:
            verdict = self.review(capture)
            verdicts.append(verdict)
            if on_verdict:
                on_verdict(capture, verdict)
        return verdicts
