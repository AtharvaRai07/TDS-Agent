import asyncio
from types import SimpleNamespace

from app.agent import TDSAgent
from app.storage import Store


class FakeMessage:
    def __init__(self, label="Open Attendance"):
        self.buttons = [[SimpleNamespace(text=label, button=SimpleNamespace(data=b"go"))]]
        self.clicked = []
        self.id = 1

    async def click(self, text):
        self.clicked.append(text)


class FakeStore:
    def __init__(self):
        self.actions = set()

    def action_seen(self, key):
        return key in self.actions

    def record_action(self, key, action):
        self.actions.add(key)


class FakeClient:
    async def iter_messages(self, *_args, **_kwargs):
        if False:
            yield None


def test_agent_does_not_open_task_from_startup_dashboard(tmp_path):
    async def run():
        message = FakeMessage()
        agent = object.__new__(TDSAgent)
        agent.settings = SimpleNamespace(
            post_click_inspection_seconds=0,
            test_open_games=frozenset(),
        )
        agent.store = Store(tmp_path / "agent.sqlite3")
        agent.client = FakeClient()
        agent._game_open_lock = asyncio.Lock()
        agent._new_task_window = False
        agent._new_game_names = None

        dashboard = """TDS 2026-09 Project 2
Total marks earned: 0
Attendance
Not attempted · Send your answer.
"""
        await agent._maybe_open_next_game(message, dashboard, ["Open Attendance"])

        assert message.clicked == []

    asyncio.run(run())


def test_test_override_opens_participation_guess_and_arms_question_gate():
    async def run():
        message = FakeMessage("Open Participation Guess 2")
        agent = object.__new__(TDSAgent)
        agent.settings = SimpleNamespace(
            post_click_inspection_seconds=0,
            test_open_games=frozenset({"participation guess 2"}),
        )
        agent.store = FakeStore()
        agent.client = FakeClient()
        agent._game_open_lock = asyncio.Lock()
        agent._new_task_window = False
        agent._new_game_names = None

        dashboard = """TDS 2026-09 Project 2
Total marks earned: 0
Participation Guess 2 · 1 mark
Attempted · Your answer: 600. You can change your guess up to three times today.
"""
        await agent._maybe_open_next_game(message, dashboard, ["Open Participation Guess 2"])

        assert message.clicked == ["Open Participation Guess 2"]
        assert agent._new_task_window is True

    asyncio.run(run())
