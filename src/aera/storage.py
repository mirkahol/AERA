"""The two stores in the architecture: the Raw DB (frames) and the Labeled DB (verdicts).

Both are single SQLite files, so a survey is easy to copy, archive and publish.
Image bytes live on disk next to the Raw DB; the database holds their paths.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from aera.schema import Capture, GpsFix, Label, Verdict


class _Database:
    schema: str = ""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(self.schema)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()


class RawDB(_Database):
    """Sessions and the frames captured in them."""

    schema = """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        source TEXT NOT NULL,
        started_at TEXT NOT NULL,
        meta TEXT NOT NULL DEFAULT '{}'
    );
    CREATE TABLE IF NOT EXISTS captures (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id),
        captured_at TEXT NOT NULL,
        image_path TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        lat REAL, lon REAL, accuracy_m REAL, heading_deg REAL, gps_source TEXT,
        meta TEXT NOT NULL DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS captures_by_session ON captures(session_id, captured_at);
    """

    def add_session(self, session_id: str, source: str, meta: dict | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, source, started_at, meta) VALUES (?,?,?,?)",
                (session_id, source, _now(), json.dumps(meta or {})),
            )

    def sessions(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT s.id, s.source, s.started_at, COUNT(c.id) AS captures, "
                "COUNT(c.lat) AS with_gps FROM sessions s "
                "LEFT JOIN captures c ON c.session_id = s.id GROUP BY s.id ORDER BY s.started_at"
            ).fetchall()
        return [dict(r) for r in rows]

    def add_capture(self, capture: Capture) -> None:
        gps = capture.gps
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO captures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    capture.id,
                    capture.session_id,
                    capture.captured_at.isoformat(),
                    capture.image_path,
                    capture.sha256,
                    capture.width,
                    capture.height,
                    gps.lat if gps else None,
                    gps.lon if gps else None,
                    gps.accuracy_m if gps else None,
                    gps.heading_deg if gps else None,
                    gps.source if gps else None,
                    json.dumps(capture.meta),
                ),
            )

    def get_capture(self, capture_id: str) -> Capture | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
        return _capture(row) if row else None

    def captures(self, session_id: str | None = None) -> list[Capture]:
        query, args = "SELECT * FROM captures", ()
        if session_id:
            query, args = query + " WHERE session_id = ?", (session_id,)
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY captured_at", args).fetchall()
        return [_capture(r) for r in rows]


class LabeledDB(_Database):
    """Council transcripts and the labels they produced."""

    schema = """
    CREATE TABLE IF NOT EXISTS council_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        capture_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        experts TEXT NOT NULL,
        moderator TEXT,
        n_experts INTEGER NOT NULL,
        n_candidates INTEGER NOT NULL,
        n_labels INTEGER NOT NULL,
        transcript TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS runs_by_capture ON council_runs(capture_id);
    CREATE TABLE IF NOT EXISTS labels (
        id TEXT PRIMARY KEY,
        run_id INTEGER NOT NULL REFERENCES council_runs(id) ON DELETE CASCADE,
        capture_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        label_type TEXT NOT NULL,
        severity INTEGER NOT NULL,
        data TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS labels_by_session ON labels(session_id);
    """

    def has_run(self, capture_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM council_runs WHERE capture_id = ? LIMIT 1", (capture_id,)
            ).fetchone()
        return row is not None

    def save_verdict(self, verdict: Verdict) -> int:
        """Store a transcript and its labels, replacing any earlier run on the same frame."""
        with self._connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM council_runs WHERE capture_id = ?", (verdict.capture_id,))
            cursor = conn.execute(
                "INSERT INTO council_runs (capture_id, session_id, created_at, experts, "
                "moderator, n_experts, n_candidates, n_labels, transcript) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    verdict.capture_id,
                    verdict.session_id,
                    _now(),
                    json.dumps(verdict.experts),
                    verdict.moderator,
                    verdict.n_experts,
                    len(verdict.candidates),
                    len(verdict.labels),
                    verdict.model_dump_json(),
                ),
            )
            run_id = cursor.lastrowid
            conn.executemany(
                "INSERT INTO labels VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        label.id,
                        run_id,
                        label.capture_id,
                        label.session_id,
                        label.label_type,
                        label.severity,
                        label.model_dump_json(),
                    )
                    for label in verdict.labels
                ],
            )
        return int(run_id)

    def verdicts(self, session_id: str | None = None) -> list[Verdict]:
        query, args = "SELECT transcript FROM council_runs", ()
        if session_id:
            query, args = query + " WHERE session_id = ?", (session_id,)
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY id", args).fetchall()
        return [Verdict.model_validate_json(r["transcript"]) for r in rows]

    def labels(
        self,
        session_id: str | None = None,
        min_severity: int = 1,
        min_agreement: float = 0.0,
        min_confidence: float = 0.0,
    ) -> list[Label]:
        query, args = "SELECT data FROM labels WHERE severity >= ?", [min_severity]
        if session_id:
            query += " AND session_id = ?"
            args.append(session_id)
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY capture_id, id", args).fetchall()
        labels = [Label.model_validate_json(r["data"]) for r in rows]
        return [
            label
            for label in labels
            if label.agreement >= min_agreement and label.confidence >= min_confidence
        ]


def _capture(row: sqlite3.Row) -> Capture:
    gps = None
    if row["lat"] is not None and row["lon"] is not None:
        gps = GpsFix(
            lat=row["lat"],
            lon=row["lon"],
            accuracy_m=row["accuracy_m"],
            heading_deg=row["heading_deg"],
            source=row["gps_source"] or "unknown",
        )
    return Capture(
        id=row["id"],
        session_id=row["session_id"],
        captured_at=datetime.fromisoformat(row["captured_at"]),
        image_path=row["image_path"],
        sha256=row["sha256"],
        width=row["width"],
        height=row["height"],
        gps=gps,
        meta=json.loads(row["meta"]),
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
