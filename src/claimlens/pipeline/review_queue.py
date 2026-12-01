"""Human-review queue: claims the pipeline should not decide alone, stored in SQLite."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from claimlens.pipeline.report import ClaimReport

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    claim TEXT NOT NULL,
    model_label TEXT NOT NULL,
    confidence REAL NOT NULL,
    report_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',   -- pending | resolved
    reviewer_label TEXT
)
"""


class ReviewQueue:
    def __init__(self, path: Path | str = "outputs/review_queue.sqlite") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute(SCHEMA)

    def add(self, report: ClaimReport) -> int:
        cur = self.conn.execute(
            "INSERT INTO reviews (created_at, claim, model_label, confidence, report_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now(UTC).isoformat(),
                report.claim,
                report.label.value,
                report.confidence,
                report.model_dump_json(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def pending(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, claim, model_label, confidence FROM reviews WHERE status = 'pending' "
            "ORDER BY confidence"
        ).fetchall()
        return [
            dict(zip(("id", "claim", "model_label", "confidence"), r, strict=True)) for r in rows
        ]

    def resolve(self, review_id: int, label: str) -> bool:
        """Record the reviewer's label; False if there is no such pending review."""
        cur = self.conn.execute(
            "UPDATE reviews SET status = 'resolved', reviewer_label = ? "
            "WHERE id = ? AND status = 'pending'",
            (label, review_id),
        )
        self.conn.commit()
        return cur.rowcount == 1
