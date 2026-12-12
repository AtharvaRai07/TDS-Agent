import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agent import TDSAgent


def test_test_agent_submission_keeps_command_prefix():
    agent = object.__new__(TDSAgent)

    submission = agent._format_submission(
        {"submission_mode": "test_agent"},
        "67545df96b160fdda9e9174152c44e748cec7d50",
    )

    assert submission == "/test_agent 67545df96b160fdda9e9174152c44e748cec7d50"


def test_test_agent_submission_rejects_non_sha1_hash():
    agent = object.__new__(TDSAgent)

    with pytest.raises(ValueError, match="40-character lowercase Git SHA-1"):
        agent._format_submission({"submission_mode": "test_agent"}, "not-a-hash")


def test_zero_mark_test_agent_task_bypasses_new_task_gate():
    message = """Agent test (0 marks). Write this exact line to a file without a newline:
Practice task tUkj84vh8U4J_OFC
Run git hash-object on the file. Send /test_agent HASH within 10 minutes.
Replace HASH with the result."""

    assert TDSAgent._is_test_agent_task(message)
    assert not TDSAgent._is_test_agent_task("Question: send /test_agent HASH")


def test_only_messages_after_startup_baseline_are_new_tasks():
    agent = object.__new__(TDSAgent)
    agent.startup_message_id = 100

    assert agent._is_new_task_message(101, edited=False)
    assert not agent._is_new_task_message(100, edited=False)
    assert not agent._is_new_task_message(101, edited=True)


def test_reply_submission_mode_is_detected():
    assert TDSAgent._requires_reply_to_message(
        "Reply to this message to submit to participation-2."
    )
    assert not TDSAgent._requires_reply_to_message("Send your answer as a new message.")


def test_configured_participation_forecast_submits_only_plain_integer():
    task = """Participation Guess 2
How many students will answer?
Send a whole number here. Reply to this message to submit."""

    assert TDSAgent._test_prediction_answer(
        task,
        frozenset({"participation guess 2"}),
        True,
        "606",
        "I cannot determine the exact count.",
        "I cannot determine the exact count.",
        "606",
    ) == "606"

    assert TDSAgent._test_prediction_answer(
        "Send whole number here. Reply to this message. /answer participation-2 ANSWER",
        frozenset({"participation guess 2"}),
        True,
        "606",
        "I cannot determine the exact count.",
        "I cannot determine the exact count.",
        "606",
    ) == "606"

    assert TDSAgent._test_prediction_answer(
        task,
        frozenset({"participation guess 2"}),
        True,
        "about 606",
        "I cannot determine the exact count.",
        "I cannot determine the exact count.",
        "about 606",
    ) is None


def test_configured_prediction_submission_still_obeys_task_and_submit_gates():
    task = """Participation Guess 2
Send a whole number here."""

    assert TDSAgent._test_prediction_answer(
        task, frozenset({"participation guess 2"}), False, "606", "606", "606"
    ) is None
    assert TDSAgent._test_prediction_answer(
        task, frozenset(), True, "606", "606", "606"
    ) is None
    assert TDSAgent._test_prediction_answer(
        "Attendance task: send a whole number here",
        frozenset({"participation guess 2"}),
        True,
        "606",
        "606",
        "606",
    ) is None


def test_answer_update_permission_requires_explicit_bot_wording():
    assert TDSAgent._allows_answer_update(
        "Your previous submission is eligible for an update."
    )
    assert TDSAgent._allows_answer_update(
        "You can change your guess up to three times."
    )
    assert not TDSAgent._allows_answer_update("Answer received.")


def test_group_submission_requires_explicit_instruction_from_task():
    assert TDSAgent._submission_target(
        {"submission_target": "bot"},
        "Send your answer in the TDS P2 group.",
    ) == "p2_group"
    assert TDSAgent._submission_target(
        {"submission_target": "p2_group"},
        "Send your answer to the group.",
    ) == "p2_group"
    assert TDSAgent._submission_target(
        {"submission_target": "p2_group"},
        "The P2 group discussed this question.",
    ) is None
    assert TDSAgent._submission_target(
        {"submission_target": "bot"},
        "Do not send this in the P2 group; reply to the bot.",
    ) == "bot"


def test_group_answer_is_sent_to_the_resolved_group():
    async def run():
        class FakeClient:
            def __init__(self):
                self.sent = []

            async def send_message(self, entity, message):
                self.sent.append((entity, message))
                return SimpleNamespace(id=21)

        class FakeStore:
            def __init__(self):
                self.updated = []

            def update_message(self, *args):
                self.updated.append(args)

        agent = object.__new__(TDSAgent)
        agent.client = FakeClient()
        agent.group_entity = "configured-p2-group"
        agent.store = FakeStore()
        agent._send_review_notice = AsyncMock()
        message = SimpleNamespace(chat_id=7, id=12)

        sent = await agent._submit_group_answer(
            message, "Question", "Best-effort answer", [], 0.4, []
        )

        assert sent.id == 21
        assert agent.client.sent == [("configured-p2-group", "Best-effort answer")]
        assert agent.store.updated[0][2] == "submitted_to_group"
        agent._send_review_notice.assert_awaited_once()

    asyncio.run(run())


def test_group_answer_correction_edits_the_original_post():
    async def run():
        class FakeClient:
            def __init__(self):
                self.edits = []

            async def edit_message(self, entity, message_id, text):
                self.edits.append((entity, message_id, text))

        class FakeStore:
            def __init__(self):
                self.updated = []

            def update_message(self, *args):
                self.updated.append(args)

        agent = object.__new__(TDSAgent)
        agent.client = FakeClient()
        agent.group_entity = "configured-p2-group"
        agent.store = FakeStore()
        agent._send_review_notice = AsyncMock()
        source_message = SimpleNamespace(chat_id=7, id=12)
        original_group_message = SimpleNamespace(id=21)

        updated = await agent._edit_group_answer(
            source_message, "Question", original_group_message,
            "Verified answer", [],
        )

        assert updated
        assert agent.client.edits == [
            ("configured-p2-group", 21, "Verified answer")
        ]
        assert agent.store.updated[0][2] == "submitted_to_group_updated"
        agent._send_review_notice.assert_awaited_once()

    asyncio.run(run())


def test_referenced_urls_are_extracted_without_trailing_punctuation():
    assert TDSAgent._extract_urls("Read https://example.com/guide/. Then answer.") == [
        "https://example.com/guide/"
    ]


def test_submission_replies_to_original_task_when_requested():
    async def run():
        class FakeClient:
            def __init__(self):
                self.sent = []

            async def get_messages(self, *_args, **_kwargs):
                return [type("Message", (), {"id": 80})()]

            async def send_message(self, entity, message, **kwargs):
                self.sent.append((entity, message, kwargs))

        class FakeStore:
            def update_message(self, *_args, **_kwargs):
                pass

        agent = object.__new__(TDSAgent)
        agent.client = FakeClient()
        agent.bot_entity = "bot"
        agent.store = FakeStore()
        agent._wait_for_submission_confirmation = lambda _baseline_id: _confirmed()
        agent._format_audit_report = lambda *_args, **_kwargs: "report"
        agent.request_games = lambda: _done()
        agent.settings = type("Settings", (), {})()

        source_message = type("TaskMessage", (), {
            "id": 42,
            "chat_id": 7,
            "raw_text": "Reply to this message to submit your answer.",
        })()
        confirmation = await agent._submit_and_confirm(
            source_message, "Question", "600", "600", [], 1.0, []
        )

        assert agent.client.sent[0] == ("bot", "600", {"reply_to": 42})
        assert confirmation["state"] == "confirmed"
        assert confirmation["baseline_id"] == "80"

    async def _confirmed():
        return {"state": "confirmed", "text": "answer received"}

    async def _done():
        return None

    asyncio.run(run())


def test_best_effort_answer_is_kept_when_verifier_remains_uncertain():
    async def run():
        submitted_answers = []

        class FakeBrain:
            async def draft_answer(self, *_args):
                return {"answer": "best effort"}

            async def verify_answer(self, *_args):
                return {
                    "supported": False,
                    "confidence": 0.2,
                    "source_indices": [],
                    "revised_answer": "",
                }

            async def revise_answer(self, *_args):
                return {"answer": ""}

        agent = object.__new__(TDSAgent)
        agent.settings = SimpleNamespace(
            auto_submit=True,
            test_open_games=frozenset(),
            min_confidence=0.82,
            min_unique_domains=2,
            max_search_results=5,
        )
        agent.brain = FakeBrain()
        agent.researcher = SimpleNamespace()

        async def submit(_message, _question, _submission, answer, *_args):
            submitted_answers.append(answer)
            return {"state": "confirmed", "text": "Answer received", "baseline_id": "10"}

        agent._submit_and_confirm = AsyncMock(side_effect=submit)
        agent._send_review_notice = AsyncMock()
        message = SimpleNamespace(raw_text="A new reasoning question.")

        await agent._solve_and_submit(
            message,
            "What is the best estimate?",
            {
                "requires_web": False,
                "answer_format": "",
                "submission_mode": "plain",
            },
            "",
        )

        assert submitted_answers == ["best effort"]
        agent._send_review_notice.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("can_update", "expected_answers"),
    [
        (True, ["first answer", "better answer"]),
        (False, ["first answer"]),
    ],
)
def test_best_effort_answer_precedes_research_and_only_corrects_when_allowed(
    can_update, expected_answers
):
    async def run():
        events = []

        class FakeBrain:
            async def draft_answer(self, _question, sources, _context, _answer_format):
                events.append("draft")
                return {"answer": "better answer" if sources else "first answer"}

            async def verify_answer(self, *_args):
                events.append("verify")
                return {
                    "supported": True,
                    "confidence": 0.96,
                    "source_indices": [0],
                    "revised_answer": "better answer",
                }

            async def revise_answer(self, *_args):
                raise AssertionError("A supported answer should not need revision")

        class FakeResearcher:
            async def extract_urls(self, _urls):
                return []

            async def search(self, _queries):
                events.append("research")
                return [{
                    "url": "https://example.com/fact",
                    "domain": "example.com",
                    "score": 1.0,
                    "content": "Relevant evidence",
                }]

        agent = object.__new__(TDSAgent)
        agent.settings = SimpleNamespace(
            auto_submit=True,
            test_open_games=frozenset(),
            min_confidence=0.82,
            min_unique_domains=1,
            max_search_results=5,
        )
        agent.brain = FakeBrain()
        agent.researcher = FakeResearcher()

        async def submit(_message, _question, _submission, answer, *_args):
            events.append(("submit", answer))
            return {
                "state": "confirmed",
                "text": "Answer received",
                "baseline_id": "10",
            }

        agent._submit_and_confirm = AsyncMock(side_effect=submit)
        agent._can_update_answer = AsyncMock(return_value=can_update)
        agent._send_review_notice = AsyncMock()
        message = SimpleNamespace(raw_text="A new question asking for a fact.")
        classification = {
            "requires_web": True,
            "search_queries": ["relevant fact"],
            "answer_format": "",
            "submission_mode": "plain",
        }

        await agent._solve_and_submit(
            message, "What is the fact?", classification, "", []
        )

        assert [event[1] for event in events if isinstance(event, tuple)] == expected_answers
        assert events.index(("submit", "first answer")) < events.index("research")
        if can_update:
            agent._can_update_answer.assert_awaited_once()
        else:
            agent._send_review_notice.assert_awaited_once()

    asyncio.run(run())
