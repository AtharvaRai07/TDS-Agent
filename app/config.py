from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw is None or not raw.strip() else int(raw)


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return default if raw is None or not raw.strip() else float(raw)


@dataclass(frozen=True)
class Settings:
    telegram_api_id: int
    telegram_api_hash: str
    telegram_phone: str
    groq_api_key: str
    groq_model: str
    tavily_api_key: str
    target_bot: str
    target_group_title: str
    target_group_id: int | None
    auto_submit: bool
    auto_open_games: bool
    test_open_games: frozenset[str]
    poll_games_seconds: int
    min_confidence: float
    min_unique_domains: int
    max_search_results: int
    max_message_age_minutes: int
    max_game_opens_per_poll: int
    submission_confirmation_seconds: int
    post_click_inspection_seconds: float
    session_name: str
    database_path: Path

    @classmethod
    def from_env(cls) -> "Settings":
        api_id = os.getenv("TG_API_ID", "").strip()
        group_id = os.getenv("TARGET_GROUP_ID", "").strip()
        return cls(
            telegram_api_id=int(api_id) if api_id else 0,
            telegram_api_hash=os.getenv("TG_API_HASH", "").strip(),
            telegram_phone=os.getenv("TG_PHONE", "").strip(),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
            tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
            target_bot=os.getenv("TARGET_BOT", "tdsiitmbot").strip().lstrip("@").lower(),
            target_group_title=os.getenv("TARGET_GROUP_TITLE", "TDS P2 group").strip(),
            target_group_id=int(group_id) if group_id else None,
            auto_submit=_bool("AUTO_SUBMIT", False),
            auto_open_games=_bool("AUTO_OPEN_GAMES", True),
            test_open_games=frozenset(
                item.strip().casefold()
                for item in os.getenv("TEST_OPEN_GAMES", "").split(",")
                if item.strip()
            ),
            poll_games_seconds=max(60, _int("POLL_GAMES_SECONDS", 1800)),
            min_confidence=_float("MIN_CONFIDENCE", 0.82),
            min_unique_domains=max(1, _int("MIN_UNIQUE_DOMAINS", 2)),
            max_search_results=max(2, min(10, _int("MAX_SEARCH_RESULTS", 6))),
            max_message_age_minutes=max(1, _int("MAX_MESSAGE_AGE_MINUTES", 30)),
            max_game_opens_per_poll=max(1, min(3, _int("MAX_GAME_OPENS_PER_POLL", 1))),
            submission_confirmation_seconds=max(3, min(45, _int("SUBMISSION_CONFIRMATION_SECONDS", 12))),
            post_click_inspection_seconds=max(0.5, min(6.0, _float("POST_CLICK_INSPECTION_SECONDS", 1.5))),
            session_name=os.getenv("TELEGRAM_SESSION", "data/tds_agent_session").strip(),
            database_path=ROOT_DIR / os.getenv("DATABASE_PATH", "data/agent.sqlite3"),
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.telegram_api_id:
            errors.append("TG_API_ID is missing or invalid")
        if not self.telegram_api_hash:
            errors.append("TG_API_HASH is missing")
        if not self.groq_api_key:
            errors.append("GROQ_API_KEY is missing")
        if not self.target_bot:
            errors.append("TARGET_BOT is missing")
        if not 0.0 <= self.min_confidence <= 1.0:
            errors.append("MIN_CONFIDENCE must be between 0 and 1")
        return errors
