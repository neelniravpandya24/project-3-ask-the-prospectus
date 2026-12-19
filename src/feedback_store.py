"""SQLite persistence for Q&A logs, user thumbs-up/down feedback, and staff dashboard."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.config import FEEDBACK_DB_PATH


class FeedbackStore:
    """Stores Q&A interactions, user feedback, and staff triage status in SQLite."""

    def __init__(self, db_path: str | Path = FEEDBACK_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    detected_language TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    feedback TEXT DEFAULT NULL,
                    feedback_comment TEXT DEFAULT '',
                    staff_status TEXT NOT NULL DEFAULT 'open',
                    staff_notes TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.commit()

    def log_interaction(
        self,
        question: str,
        detected_language: str,
        answer: str,
        status: str,
        confidence: float,
        sources: list[dict],
        feedback: str | None = None,
        feedback_comment: str = "",
    ) -> int:
        """Insert a Q&A log entry and return its row ID."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO qa_logs (
                    created_at, question, detected_language, answer,
                    status, confidence, sources_json, feedback, feedback_comment
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    question,
                    detected_language,
                    answer,
                    status,
                    float(confidence),
                    json.dumps(sources, ensure_ascii=False),
                    feedback,
                    feedback_comment,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_feedback(
        self,
        log_id: int,
        feedback: str,
        comment: str = "",
    ) -> None:
        """Save thumbs-up ('up') or thumbs-down ('down') feedback for an existing log."""
        if feedback not in ("up", "down"):
            raise ValueError("feedback must be 'up' or 'down'")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE qa_logs
                SET feedback = ?, feedback_comment = ?
                WHERE id = ?
                """,
                (feedback, comment.strip(), int(log_id)),
            )
            conn.commit()

    def update_staff_review(
        self,
        log_id: int,
        staff_status: str,
        staff_notes: str = "",
    ) -> None:
        """Update staff triage status ('open', 'reviewed', 'resolved') and notes."""
        if staff_status not in ("open", "reviewed", "resolved"):
            raise ValueError("staff_status must be 'open', 'reviewed', or 'resolved'")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE qa_logs
                SET staff_status = ?, staff_notes = ?
                WHERE id = ?
                """,
                (staff_status, staff_notes.strip(), int(log_id)),
            )
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        data = dict(row)
        try:
            data["sources"] = json.loads(data.get("sources_json") or "[]")
        except Exception:
            data["sources"] = []
        return data

    def get_all_logs(self, limit: int = 500) -> list[dict]:
        """Return recent Q&A logs ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM qa_logs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_staff_attention_items(self) -> list[dict]:
        """Return unanswered (insufficient_evidence) and negatively rated (down) items."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM qa_logs
                WHERE status = 'insufficient_evidence' OR feedback = 'down'
                ORDER BY
                    CASE staff_status WHEN 'open' THEN 0 WHEN 'reviewed' THEN 1 ELSE 2 END,
                    id DESC
                """
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_summary_metrics(self) -> dict:
        """Return counts for dashboard metrics."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'answered' THEN 1 ELSE 0 END) AS answered,
                    SUM(CASE WHEN status = 'insufficient_evidence' THEN 1 ELSE 0 END) AS unanswered,
                    SUM(CASE WHEN status = 'safety_refused' THEN 1 ELSE 0 END) AS safety_refused,
                    SUM(CASE WHEN feedback = 'up' THEN 1 ELSE 0 END) AS thumbs_up,
                    SUM(CASE WHEN feedback = 'down' THEN 1 ELSE 0 END) AS thumbs_down,
                    SUM(CASE WHEN (status = 'insufficient_evidence' OR feedback = 'down')
                             AND staff_status = 'open' THEN 1 ELSE 0 END) AS open_attention
                FROM qa_logs
                """
            ).fetchone()
        return {k: int(row[k] or 0) for k in row.keys()}
