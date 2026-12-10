"""SQLite persistence layer for StudyPulse AI."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.ai_engine.adaptive import DEFAULT_BKT

_DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "studypulse.db"
DB_PATH = Path("/tmp/studypulse.db") if os.environ.get("VERCEL") else _DEFAULT_DB


def _ensure_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS lectures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            source_type TEXT NOT NULL,
            source_ref TEXT NOT NULL,
            word_count INTEGER NOT NULL,
            raw_text TEXT NOT NULL,
            analysis_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS topic_mastery (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lecture_id INTEGER NOT NULL,
            topic TEXT NOT NULL,
            mastery REAL NOT NULL DEFAULT 0.25,
            attempts INTEGER NOT NULL DEFAULT 0,
            correct_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            UNIQUE(lecture_id, topic),
            FOREIGN KEY(lecture_id) REFERENCES lectures(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS quiz_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lecture_id INTEGER NOT NULL,
            question_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            selected_answer TEXT NOT NULL,
            correct_answer TEXT NOT NULL,
            is_correct INTEGER NOT NULL,
            prior_mastery REAL NOT NULL,
            new_mastery REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(lecture_id) REFERENCES lectures(id) ON DELETE CASCADE
        );
        """
    )


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    _ensure_tables(conn)
    return conn


def init_db() -> None:
    with get_conn() as conn:
        _ensure_tables(conn)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_lecture(
    title: str,
    source_type: str,
    source_ref: str,
    raw_text: str,
    analysis: dict[str, Any],
) -> int:
    now = _now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO lectures (title, source_type, source_ref, word_count, raw_text, analysis_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title,
                source_type,
                source_ref,
                int(analysis.get("word_count", 0)),
                raw_text,
                json.dumps(analysis),
                now,
            ),
        )
        lecture_id = int(cur.lastrowid)

        # Initialize BKT topic mastery arms from MCQs & keyphrases
        topics = {q["topic"] for q in analysis.get("mcqs", [])}
        if not topics:
            topics = {kp["term"] for kp in analysis.get("keyphrases", [])[:5]}

        for topic in topics:
            conn.execute(
                """
                INSERT OR IGNORE INTO topic_mastery (lecture_id, topic, mastery, attempts, correct_count, updated_at)
                VALUES (?, ?, ?, 0, 0, ?)
                """,
                (lecture_id, topic, DEFAULT_BKT.p_init, now),
            )
    return lecture_id


def list_lectures() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, title, source_type, source_ref, word_count, created_at
            FROM lectures
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_lecture(lecture_id: int) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM lectures WHERE id = ?",
            (lecture_id,),
        ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["analysis"] = json.loads(data.pop("analysis_json"))
        data["topic_mastery"] = get_topic_mastery(lecture_id)
        data["quiz_history"] = get_quiz_history(lecture_id)
        return data


def delete_lecture(lecture_id: int) -> bool:
    with get_conn() as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        cur = conn.execute("DELETE FROM lectures WHERE id = ?", (lecture_id,))
        return cur.rowcount > 0


def get_topic_mastery(lecture_id: int) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT topic, mastery, attempts, correct_count, updated_at
            FROM topic_mastery
            WHERE lecture_id = ?
            ORDER BY mastery ASC, attempts ASC
            """,
            (lecture_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_topic_row(lecture_id: int, topic: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT topic, mastery, attempts, correct_count
            FROM topic_mastery
            WHERE lecture_id = ? AND topic = ?
            """,
            (lecture_id, topic),
        ).fetchone()
    return dict(row) if row else None


def record_quiz_attempt(
    lecture_id: int,
    question_id: str,
    topic: str,
    selected_answer: str,
    correct_answer: str,
    is_correct: bool,
    prior_mastery: float,
    new_mastery: float,
) -> None:
    now = _now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO topic_mastery (lecture_id, topic, mastery, attempts, correct_count, updated_at)
            VALUES (?, ?, ?, 1, ?, ?)
            ON CONFLICT(lecture_id, topic) DO UPDATE SET
                mastery = excluded.mastery,
                attempts = topic_mastery.attempts + 1,
                correct_count = topic_mastery.correct_count + excluded.correct_count,
                updated_at = excluded.updated_at
            """,
            (lecture_id, topic, new_mastery, 1 if is_correct else 0, now),
        )
        conn.execute(
            """
            INSERT INTO quiz_attempts (
                lecture_id, question_id, topic, selected_answer, correct_answer,
                is_correct, prior_mastery, new_mastery, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lecture_id,
                question_id,
                topic,
                selected_answer,
                correct_answer,
                1 if is_correct else 0,
                prior_mastery,
                new_mastery,
                now,
            ),
        )


def get_quiz_history(lecture_id: int) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT question_id, topic, selected_answer, correct_answer, is_correct,
                   prior_mastery, new_mastery, created_at
            FROM quiz_attempts
            WHERE lecture_id = ?
            ORDER BY id DESC
            LIMIT 50
            """,
            (lecture_id,),
        ).fetchall()
    return [dict(r) for r in rows]
