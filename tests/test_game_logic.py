from types import SimpleNamespace

from app.game_logic import (
    discover_game_candidates,
    dashboard_game_states,
    game_action_key,
    game_status,
    is_games_dashboard,
    is_safe_game_button,
    looks_like_help_or_status,
)


DASHBOARD = """TDS 2026-09 Project 2
Total marks earned: 0
P2 group: TDS P2 group · Registered
Attendance · 0 marks
Attempted · 2 of 3 tries left today.
Form a Group · 0 marks
Completed · Your group is registered
Participation Guess 2 · 1 mark
Not attempted · Send your guess by Sunday.
Split the Marks · 1 mark
Attempted · Your answer: 0. You can change it until EOD.
"""
BUTTONS = [
    "Open Attendance",
    "Open Form a Group",
    "Open Participation Guess 2",
    "Open Split the Marks",
    "Refresh games",
]


def test_dashboard_is_not_mistaken_for_question():
    assert is_games_dashboard(DASHBOARD, BUTTONS)
    assert not looks_like_help_or_status("What is the answer to this question?")


def test_only_clearly_pending_or_remaining_tries_are_eligible():
    candidates = discover_game_candidates(DASHBOARD, BUTTONS)
    labels = [candidate.label for candidate in candidates]
    assert labels == ["Open Participation Guess 2", "Open Attendance"]


def test_game_action_key_changes_when_dashboard_status_changes():
    first = game_action_key("2026-12-12", "Attendance", "Not attempted · 2 tries left")
    unchanged = game_action_key("2026-12-12", "Attendance", "Not attempted · 2 tries left")
    updated = game_action_key("2026-12-12", "Attendance", "Not attempted · 1 try left")

    assert first == unchanged
    assert first != updated


def test_dashboard_game_states_normalize_names_and_keep_eligibility():
    states = dashboard_game_states(DASHBOARD, BUTTONS)

    assert states["participation guess 2"][0] is True
    assert states["form a group"][0] is False


def test_status_parser_skips_completed_and_already_answered_editable_tasks():
    assert game_status(DASHBOARD, "Form a Group")[0] is False
    assert game_status(DASHBOARD, "Split the Marks")[0] is False
    assert game_status(DASHBOARD, "Participation Guess 2")[0] is True


def test_editable_attempt_can_be_opened_only_for_explicit_test_override():
    dashboard = """TDS 2026-09 Project 2
Total marks earned: 0
Participation Guess 2 · 1 mark
Attempted · Your answer: 600. You can change your guess up to three times today.
"""

    assert not discover_game_candidates(dashboard, ["Open Participation Guess 2"])
    candidates = discover_game_candidates(
        dashboard,
        ["Open Participation Guess 2"],
        allow_editable_games=frozenset({"participation guess 2"}),
    )
    assert [item.label for item in candidates] == ["Open Participation Guess 2"]


def test_test_override_opens_named_game_when_dashboard_status_is_unclear():
    dashboard = """TDS 2026-09 Project 2
Total marks earned: 0
Participation Guess 2 · 1 mark
Your previous submission is eligible for an update.
"""

    assert not discover_game_candidates(dashboard, ["Open Participation Guess 2"])
    candidates = discover_game_candidates(
        dashboard,
        ["Open Participation Guess 2"],
        allow_editable_games=frozenset({"participation guess 2"}),
    )

    assert [item.label for item in candidates] == ["Open Participation Guess 2"]
    assert not discover_game_candidates(
        """TDS 2026-09 Project 2
Total marks earned: 0
Participation Guess 2 · 1 mark
Completed · Deadline passed.
""",
        ["Open Participation Guess 2"],
        allow_editable_games=frozenset({"participation guess 2"}),
    )


def test_play_games_requires_question_availability():
    assert is_games_dashboard("4 questions available", ["Play games"])
    assert not is_games_dashboard("Welcome back", ["Play games"])


def test_safe_button_filter_allows_navigation_but_blocks_sensitive_buttons():
    allowed = SimpleNamespace(text="Open Attendance", button=SimpleNamespace(data=b"go"))
    class KeyboardButtonRequestPhone:
        pass

    class KeyboardButtonUrl:
        pass

    phone = SimpleNamespace(text="Open Attendance", button=KeyboardButtonRequestPhone())
    link = SimpleNamespace(text="Open Attendance", button=KeyboardButtonUrl())

    class FakeMessage:
        buttons = [[allowed]]

    assert is_safe_game_button(FakeMessage(), "Open Attendance")

    class PhoneMessage:
        buttons = [[phone]]

    class LinkMessage:
        buttons = [[link]]

    assert not is_safe_game_button(PhoneMessage(), "Open Attendance")
    assert not is_safe_game_button(LinkMessage(), "Open Attendance")
