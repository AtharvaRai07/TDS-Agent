from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class Store:
    """Persistent state for message deduplication, context and game actions."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=20)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=20000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    chat_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    task_text TEXT,
                    answer TEXT,
                    content_hash TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (chat_id, message_id)
                )
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(messages)")}
            if "content_hash" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN content_hash TEXT")

            db.execute("""
                CREATE TABLE IF NOT EXISTS group_context (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL,
                    sender TEXT,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_group_context_created ON group_context(created_at)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS actions (
                    action_key TEXT PRIMARY KEY,
                    action TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS dashboard_games (
                    game_name TEXT PRIMARY KEY,
                    eligible INTEGER NOT NULL,
                    status_excerpt TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def claim_message(self, chat_id: int, message_id: int, content_hash: str = "") -> bool:
        """Claim a new message or a materially edited version of an existing message."""
        now = self._now()
        with self._connect() as db:
            row = db.execute(
                "SELECT content_hash, status FROM messages WHERE chat_id=? AND message_id=?",
                (chat_id, message_id),
            ).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO messages(chat_id,message_id,status,content_hash,created_at,updated_at) "
                    "VALUES(?,?, 'processing', ?, ?, ?)",
                    (chat_id, message_id, content_hash, now, now),
                )
                return True
            old_hash = row["content_hash"] or ""
            if content_hash == old_hash:
                return False
            db.execute(
                "UPDATE messages SET status='processing', content_hash=?, updated_at=? "
                "WHERE chat_id=? AND message_id=?",
                (content_hash, now, chat_id, message_id),
            )
            return True

    def update_message(self, chat_id: int, message_id: int, status: str,
                       task_text: str | None = None, answer: str | None = None) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE messages SET status=?, task_text=COALESCE(?, task_text), "
                "answer=COALESCE(?, answer), updated_at=? WHERE chat_id=? AND message_id=?",
                (status, task_text, answer, self._now(), chat_id, message_id),
            )

    def add_group_message(self, message_id: int, sender: str, text: str) -> None:
        if not text.strip():
            return
        with self._connect() as db:
            db.execute(
                "INSERT INTO group_context(message_id,sender,text,created_at) VALUES(?,?,?,?)",
                (message_id, sender[:80], text[:3000], self._now()),
            )
            db.execute("""
                DELETE FROM group_context WHERE id NOT IN (
                    SELECT id FROM group_context ORDER BY id DESC LIMIT 150
                )
            """)

    def recent_group_context(self, limit: int = 30) -> str:
        with self._connect() as db:
            rows = db.execute(
                "SELECT sender,text FROM group_context ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return "\n".join(f"{row['sender']}: {row['text']}" for row in reversed(rows))

    def action_seen(self, key: str) -> bool:
        with self._connect() as db:
            return db.execute("SELECT 1 FROM actions WHERE action_key=?", (key,)).fetchone() is not None

    def record_action(self, key: str, action: str) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO actions(action_key,action,created_at) VALUES(?,?,?)",
                (key, action[:200], self._now()),
            )

    def clear_game_open_actions(self) -> None:
        with self._connect() as db:
            db.execute(
                "DELETE FROM actions WHERE action_key LIKE 'game-open:%' "
                "OR action_key LIKE 'play-games:%'"
            )

    def clear_game_open_action(self, game_name: str) -> None:
        action = f"Open {game_name.strip()}"
        with self._connect() as db:
            db.execute("DELETE FROM actions WHERE lower(action)=lower(?)", (action,))

    def observe_dashboard(self, states: dict[str, tuple[bool, str]]) -> list[str]:
        """Record a dashboard; report games that newly became eligible after baseline."""
        now = self._now()
        newly_eligible: list[str] = []
        with self._connect() as db:
            has_baseline = db.execute("SELECT 1 FROM dashboard_games LIMIT 1").fetchone() is not None
            for game_name, (eligible, excerpt) in states.items():
                previous = db.execute(
                    "SELECT eligible,status_excerpt FROM dashboard_games WHERE game_name=?", (game_name,)
                ).fetchone()
                status = excerpt.casefold()
                previous_status = previous["status_excerpt"].casefold() if previous else ""
                explicit_new_question = any(
                    marker in status and marker not in previous_status
                    for marker in ("new question", "new questions", "question available", "questions available")
                )
                if has_baseline and eligible and (
                    previous is None
                    or not previous["eligible"]
                    or explicit_new_question
                ):
                    newly_eligible.append(game_name)
                db.execute(
                    "INSERT INTO dashboard_games(game_name,eligible,status_excerpt,updated_at) "
                    "VALUES(?,?,?,?) ON CONFLICT(game_name) DO UPDATE SET "
                    "eligible=excluded.eligible,status_excerpt=excluded.status_excerpt,"
                    "updated_at=excluded.updated_at",
                    (game_name, int(eligible), excerpt[:900], now),
                )
            if states:
                placeholders = ",".join("?" for _ in states)
                db.execute(
                    f"UPDATE dashboard_games SET eligible=0,updated_at=? "
                    f"WHERE game_name NOT IN ({placeholders})",
                    (now, *states.keys()),
                )
        return newly_eligible

    def get_message_status(self, chat_id: int, message_id: int) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT status FROM messages WHERE chat_id=? AND message_id=?",
                (chat_id, message_id),
            ).fetchone()
        return row["status"] if row else None
