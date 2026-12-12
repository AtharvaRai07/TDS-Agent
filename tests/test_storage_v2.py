from pathlib import Path

from app.storage import Store


def test_message_dedup_allows_edited_content(tmp_path: Path):
    store = Store(tmp_path / "agent.sqlite3")
    assert store.claim_message(1, 10, "hash-a") is True
    assert store.claim_message(1, 10, "hash-a") is False
    assert store.claim_message(1, 10, "hash-b") is True


def test_action_is_persistent_and_idempotent(tmp_path: Path):
    store = Store(tmp_path / "agent.sqlite3")
    key = "game-open:2026-12-12:participation guess 2"
    assert not store.action_seen(key)
    store.record_action(key, "Open Participation Guess 2")
    assert store.action_seen(key)


def test_new_task_clears_only_game_open_deduplication(tmp_path: Path):
    store = Store(tmp_path / "agent.sqlite3")
    store.record_action("game-open:2026-12-12:attendance:abc", "Open Attendance")
    store.record_action("play-games:2026-12-12", "Play games")
    store.record_action("unrelated-action", "Unrelated")

    store.clear_game_open_actions()

    assert not store.action_seen("game-open:2026-12-12:attendance:abc")
    assert not store.action_seen("play-games:2026-12-12")
    assert store.action_seen("unrelated-action")


def test_clear_game_open_action_only_clears_selected_game(tmp_path: Path):
    store = Store(tmp_path / "agent.sqlite3")
    store.record_action("game-open:2026-12-12:participation guess 2:abc", "Open Participation Guess 2")
    store.record_action("game-open:2026-12-12:attendance:def", "Open Attendance")

    store.clear_game_open_action("participation guess 2")

    assert not store.action_seen("game-open:2026-12-12:participation guess 2:abc")
    assert store.action_seen("game-open:2026-12-12:attendance:def")


def test_dashboard_baseline_ignores_existing_tasks_and_detects_newly_available_ones(tmp_path: Path):
    store = Store(tmp_path / "agent.sqlite3")
    current = {
        "attendance": (True, "not attempted"),
        "form a group": (False, "completed"),
    }

    assert store.observe_dashboard(current) == []
    assert store.observe_dashboard(current) == []
    assert store.observe_dashboard({
        **current,
        "participation guess 2": (True, "not attempted"),
    }) == ["participation guess 2"]
    assert store.observe_dashboard({
        **current,
        "participation guess 2": (True, "not attempted"),
    }) == []


def test_dashboard_detects_explicit_new_question_without_status_reset(tmp_path: Path):
    store = Store(tmp_path / "agent.sqlite3")
    assert store.observe_dashboard({"attendance": (True, "not attempted")}) == []

    assert store.observe_dashboard({
        "attendance": (True, "not attempted · new question available"),
    }) == ["attendance"]


def test_existing_v1_database_is_migrated(tmp_path: Path):
    import sqlite3

    path = tmp_path / "v1.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("""
            CREATE TABLE messages (
                chat_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                task_text TEXT,
                answer TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (chat_id, message_id)
            )
        """)
        db.execute("""
            CREATE TABLE group_context (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id INTEGER NOT NULL,
                sender TEXT,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE actions (
                action_key TEXT PRIMARY KEY,
                action TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

    store = Store(path)
    with sqlite3.connect(path) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(messages)")}
    assert "content_hash" in columns
    assert store.claim_message(99, 100, "first-edit") is True
