from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GameCandidate:
    label: str
    game_name: str
    priority: int
    status_excerpt: str


def normalize_label(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip()).casefold()


def game_action_key(day: str, game_name: str, status_excerpt: str) -> str:
    status_hash = hashlib.sha256(normalize_label(status_excerpt).encode("utf-8")).hexdigest()[:16]
    return f"game-open:{day}:{normalize_label(game_name)}:{status_hash}"


def is_games_dashboard(text: str, buttons: list[str]) -> bool:
    body = (text or "").casefold()
    normalized = [normalize_label(button) for button in buttons]
    has_navigation = any(
        label.startswith("open ") or label in {"play games", "refresh games"}
        for label in normalized
    )
    dashboard_markers = (
        "total marks earned",
        "p2 group",
        "questions available",
        "tds 2026-09 project 2",
    )
    return has_navigation and any(marker in body for marker in dashboard_markers)


def looks_like_help_or_status(text: str) -> bool:
    body = (text or "").casefold()
    if not body:
        return True
    if "tds 2026-09 project 2" in body and "total marks earned" in body:
        return True
    help_markers = (
        "while a private question is open",
        "you can also reply to the question",
        "send your answer as a message",
        "use /answer game answer",
        "use /test_agent to test",
        "see your account and next steps",
        "check /games often",
    )
    return any(marker in body for marker in help_markers) and not _contains_question_prompt(body)


def _contains_question_prompt(body: str) -> bool:
    prompt_markers = (
        "your task is",
        "answer the following",
        "question:",
        "send a whole number",
        "what is the",
        "calculate",
        "find the",
        "which of the following",
        "reply with",
    )
    return any(marker in body for marker in prompt_markers)


def _game_excerpt(text: str, game_name: str, max_chars: int = 900) -> str:
    lines = (text or "").splitlines()
    target = normalize_label(game_name)
    for index, line in enumerate(lines):
        normalized = normalize_label(line)
        if target and (normalized.startswith(target) or target in normalized):
            collected = [line]
            for following in lines[index + 1 : index + 7]:
                # A likely next game heading starts a new section.
                candidate = normalize_label(following)
                if any(
                    candidate.startswith(prefix)
                    for prefix in (
                        "attendance",
                        "form a group",
                        "participation guess",
                        "split the marks",
                    )
                ):
                    break
                collected.append(following)
            return "\n".join(collected)[:max_chars]
    return ""


def game_status(
    text: str,
    game_name: str,
    *,
    allow_editable: bool = False,
    force_open: bool = False,
) -> tuple[bool, int, str]:
    """Return (eligible, priority, excerpt) using explicit dashboard status only.

    Priority 0 = never attempted; priority 1 = explicit remaining tries or new questions.
    Previously submitted/editable answers are deliberately not reopened automatically.
    """
    excerpt = _game_excerpt(text, game_name)
    body = normalize_label(excerpt)
    if not body:
        return False, 99, ""

    blockers = (
        "completed",
        "no tries left",
        "0 of 0 tries left",
        "deadline passed",
        "closed",
        "not available",
    )
    if any(token in body for token in blockers):
        return False, 99, excerpt

    if force_open:
        return True, 1, excerpt

    # An attempted answer that can still be edited is not a new task.
    if "attempted" in body and ("your answer" in body or "you can change" in body):
        if allow_editable and any(marker in body for marker in ("you can change", "change your guess")):
            return True, 1, excerpt
        return False, 99, excerpt

    if "not attempted" in body:
        return True, 0, excerpt

    # Allow another attempt only when the dashboard explicitly says tries remain.
    match = re.search(r"(\d+)\s+of\s+\d+\s+tries\s+left", body)
    if match and int(match.group(1)) > 0:
        return True, 1, excerpt
    match = re.search(r"(\d+)\s+tries\s+left", body)
    if match and int(match.group(1)) > 0:
        return True, 1, excerpt

    if "new question" in body or "new questions" in body:
        if "available" in body:
            return True, 1, excerpt

    return False, 99, excerpt


def discover_game_candidates(
    text: str,
    buttons: list[str],
    *,
    allow_editable_games: frozenset[str] = frozenset(),
) -> list[GameCandidate]:
    candidates: list[GameCandidate] = []
    for label in buttons:
        clean = (label or "").strip()
        if not clean.casefold().startswith("open "):
            continue
        game_name = clean[5:].strip()
        eligible, priority, excerpt = game_status(
            text,
            game_name,
            allow_editable=normalize_label(game_name) in allow_editable_games,
            force_open=normalize_label(game_name) in allow_editable_games,
        )
        if eligible:
            candidates.append(GameCandidate(clean, game_name, priority, excerpt))
    candidates.sort(key=lambda item: (item.priority, normalize_label(item.label)))
    return candidates


def dashboard_game_states(text: str, buttons: list[str]) -> dict[str, tuple[bool, str]]:
    states: dict[str, tuple[bool, str]] = {}
    for label in buttons:
        clean = (label or "").strip()
        if not clean.casefold().startswith("open "):
            continue
        game_name = clean[5:].strip()
        eligible, _, excerpt = game_status(text, game_name)
        states[normalize_label(game_name)] = (eligible, excerpt)
    return states


def is_safe_game_button(message, label: str) -> bool:
    """Only permit known navigation labels; never share contact/location or open URLs."""
    target = normalize_label(label)
    if not (target.startswith("open ") or target == "play games"):
        return False
    try:
        for row in (message.buttons or []):
            for wrapper in row:
                if normalize_label(getattr(wrapper, "text", "")) != target:
                    continue
                raw = getattr(wrapper, "button", wrapper)
                name = type(raw).__name__.casefold()
                forbidden = (
                    "url",
                    "requestphone",
                    "requestgeolocation",
                    "requestlocation",
                    "switchinline",
                    "webview",
                    "simplewebview",
                    "auth",
                    "buy",
                    "game",
                )
                return not any(token in name for token in forbidden)
    except Exception:
        return False
    return False
