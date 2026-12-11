"""SQLite database layer for VaultMind AI (documents, chunks, expenses, reminders, flashcards, security logs)."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "vaultmind.db"

_DB_LOCK = threading.RLock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_db_path() -> Path:
    return DB_PATH


def set_db_path(path: Path) -> None:
    global DB_PATH
    DB_PATH = path


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK:
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                source_type TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 1,
                pii_count INTEGER NOT NULL DEFAULT 0,
                risk_label TEXT NOT NULL DEFAULT 'safe',
                risk_score REAL NOT NULL DEFAULT 0.0,
                summary TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL,
                page_num INTEGER NOT NULL DEFAULT 1,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                content TEXT NOT NULL,
                redacted_content TEXT NOT NULL,
                FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER,
                merchant TEXT NOT NULL,
                amount REAL NOT NULL,
                currency TEXT NOT NULL DEFAULT 'INR',
                category TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                expense_date TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                due_at TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'medium',
                status TEXT NOT NULL DEFAULT 'pending',
                source_doc_id INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY(source_doc_id) REFERENCES documents(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS flashcards (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT 'General',
                easiness REAL NOT NULL DEFAULT 2.5,
                interval_days INTEGER NOT NULL DEFAULT 0,
                repetitions INTEGER NOT NULL DEFAULT 0,
                next_review_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS security_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                pii_types TEXT NOT NULL DEFAULT '[]',
                pii_count INTEGER NOT NULL DEFAULT 0,
                risk_label TEXT NOT NULL DEFAULT 'safe',
                risk_score REAL NOT NULL DEFAULT 0.0,
                llm_routed_to TEXT NOT NULL DEFAULT 'local_ollama',
                preview TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                intent TEXT NOT NULL DEFAULT '',
                citations_json TEXT NOT NULL DEFAULT '[]',
                security_json TEXT NOT NULL DEFAULT '{}',
                latency_ms REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL
            );
            """
        )


def insert_document(
    title: str,
    source_type: str,
    page_count: int,
    pii_count: int,
    risk_label: str,
    risk_score: float,
    summary: str,
    chunks: List[Dict[str, Any]],
) -> int:
    now = _utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (title, source_type, page_count, pii_count, risk_label, risk_score, summary, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (title, source_type, page_count, pii_count, risk_label, risk_score, summary, now),
        )
        doc_id = int(cur.lastrowid)
        for idx, ch in enumerate(chunks):
            conn.execute(
                """
                INSERT INTO chunks (doc_id, page_num, chunk_index, content, redacted_content)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    int(ch.get("page_num", 1)),
                    idx,
                    ch["content"],
                    ch.get("redacted_content", ch["content"]),
                ),
            )
    return doc_id


def list_documents() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT d.*, COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.doc_id = d.id
            GROUP BY d.id
            ORDER BY d.id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def delete_document(doc_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0


def get_all_chunks() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.doc_id, c.page_num, c.chunk_index, c.content, c.redacted_content,
                   d.title AS doc_title, d.source_type
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            ORDER BY c.id ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_document_chunks(doc_id: int) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.doc_id, c.page_num, c.chunk_index, c.content, c.redacted_content,
                   d.title AS doc_title, d.source_type
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE c.doc_id = ?
            ORDER BY c.page_num ASC, c.chunk_index ASC
            """,
            (doc_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def insert_expense(
    merchant: str,
    amount: float,
    category: str,
    confidence: float = 1.0,
    expense_date: Optional[str] = None,
    notes: str = "",
    doc_id: Optional[int] = None,
    currency: str = "INR",
) -> int:
    now = _utc_now_iso()
    exp_date = expense_date or datetime.now().strftime("%Y-%m-%d")
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO expenses (doc_id, merchant, amount, currency, category, confidence, expense_date, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, merchant, float(amount), currency, category, float(confidence), exp_date, notes, now),
        )
        return int(cur.lastrowid)


def list_expenses(category: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if category:
            rows = conn.execute(
                "SELECT * FROM expenses WHERE LOWER(category) = LOWER(?) ORDER BY expense_date DESC, id DESC",
                (category,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM expenses ORDER BY expense_date DESC, id DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def delete_expense(expense_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
        return cur.rowcount > 0


def insert_reminder(
    title: str,
    due_at: str,
    priority: str = "medium",
    source_doc_id: Optional[int] = None,
) -> int:
    now = _utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO reminders (title, due_at, priority, status, source_doc_id, created_at)
            VALUES (?, ?, ?, 'pending', ?, ?)
            """,
            (title, due_at, priority, source_doc_id, now),
        )
        return int(cur.lastrowid)


def list_reminders(status: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE status = ? ORDER BY due_at ASC, id DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM reminders ORDER BY CASE WHEN status='pending' THEN 0 ELSE 1 END, due_at ASC, id DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def update_reminder_status(reminder_id: int, status: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute("UPDATE reminders SET status = ? WHERE id = ?", (status, reminder_id))
        return cur.rowcount > 0


def delete_reminder(reminder_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
        return cur.rowcount > 0


def insert_flashcards(cards: List[Dict[str, Any]], doc_id: Optional[int] = None) -> List[int]:
    now = _utc_now_iso()
    ids: List[int] = []
    with get_conn() as conn:
        for card in cards:
            cur = conn.execute(
                """
                INSERT INTO flashcards (doc_id, question, answer, topic, easiness, interval_days, repetitions, next_review_at, created_at)
                VALUES (?, ?, ?, ?, 2.5, 0, 0, ?, ?)
                """,
                (doc_id, card["question"], card["answer"], card.get("topic", "General"), now, now),
            )
            ids.append(int(cur.lastrowid))
    return ids


def list_flashcards(due_only: bool = False) -> List[Dict[str, Any]]:
    now = _utc_now_iso()
    with get_conn() as conn:
        if due_only:
            rows = conn.execute(
                "SELECT * FROM flashcards WHERE next_review_at <= ? ORDER BY next_review_at ASC, id ASC",
                (now,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM flashcards ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def review_flashcard_sm2(card_id: int, quality: int) -> Optional[Dict[str, Any]]:
    """Apply SM-2 spaced repetition algorithm (quality: 0=Again, 3=Hard, 4=Good, 5=Easy)."""
    q = max(0, min(5, int(quality)))
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM flashcards WHERE id = ?", (card_id,)).fetchone()
        if not row:
            return None
        easiness = float(row["easiness"])
        interval = int(row["interval_days"])
        reps = int(row["repetitions"])

        if q < 3:
            reps = 0
            interval = 1
        else:
            if reps == 0:
                interval = 1
            elif reps == 1:
                interval = 6
            else:
                interval = max(1, round(interval * easiness))
            reps += 1

        easiness = max(1.3, easiness + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)))
        next_due = (datetime.now(timezone.utc) + timedelta(days=interval)).isoformat(timespec="seconds")

        conn.execute(
            """
            UPDATE flashcards
            SET easiness = ?, interval_days = ?, repetitions = ?, next_review_at = ?
            WHERE id = ?
            """,
            (round(easiness, 3), interval, reps, next_due, card_id),
        )
        updated = conn.execute("SELECT * FROM flashcards WHERE id = ?", (card_id,)).fetchone()
        return dict(updated) if updated else None


def log_security_event(
    action: str,
    pii_types: List[str],
    pii_count: int,
    risk_label: str,
    risk_score: float,
    llm_routed_to: str,
    preview: str,
) -> None:
    now = _utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO security_logs (action, pii_types, pii_count, risk_label, risk_score, llm_routed_to, preview, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (action, json.dumps(pii_types), int(pii_count), risk_label, float(risk_score), llm_routed_to, preview[:180], now),
        )


def list_security_logs(limit: int = 30) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM security_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        try:
            d["pii_types"] = json.loads(d["pii_types"])
        except Exception:
            d["pii_types"] = []
        items.append(d)
    return items


def save_chat_message(
    role: str,
    content: str,
    intent: str = "",
    citations: Optional[List[Dict[str, Any]]] = None,
    security: Optional[Dict[str, Any]] = None,
    latency_ms: float = 0.0,
) -> None:
    now = _utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO chat_history (role, content, intent, citations_json, security_json, latency_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                role,
                content,
                intent,
                json.dumps(citations or []),
                json.dumps(security or {}),
                float(latency_ms),
                now,
            ),
        )


def list_chat_history(limit: int = 40) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM chat_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    items = []
    for r in reversed(rows):
        d = dict(r)
        d["citations"] = json.loads(d.pop("citations_json", "[]"))
        d["security"] = json.loads(d.pop("security_json", "{}"))
        items.append(d)
    return items
