import asyncio
from types import SimpleNamespace

from app.agent import TDSAgent
from app.storage import Store


class FakeMessage:
    def __init__(self):
        self.buttons = [[SimpleNamespace(text="Open Attendance", button=SimpleNamespace(data=b"go"))]]
        self.clicked = []
        self.id = 1

    async def click(self, text):
        self.clicked.append(text)


class FakeClient:
    async def iter_messages(self, *_args, **_kwargs):
        if False:
            yield None


def test_agent_does_not_open_task_from_startup_dashboard(tmp_path):
    async def run():
        message = FakeMessage()
        agent = object.__new__(TDSAgent)
        agent.settings = SimpleNamespace(post_click_inspection_seconds=0)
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
