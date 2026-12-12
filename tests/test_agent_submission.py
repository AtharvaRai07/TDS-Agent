import asyncio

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
        await agent._submit_and_confirm(source_message, "Question", "600", "600", [], 1.0, [])

        assert agent.client.sent[0] == ("bot", "600", {"reply_to": 42})

    async def _confirmed():
        return {"state": "confirmed", "text": "answer received"}

    async def _done():
        return None

    asyncio.run(run())
