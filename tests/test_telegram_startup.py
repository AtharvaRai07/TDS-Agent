import asyncio

import pytest

import main


class FakeClient:
    def __init__(self, authorized):
        self.authorized = authorized
        self.calls = []

    async def start(self, phone=None):
        self.calls.append(("start", phone))

    async def connect(self):
        self.calls.append(("connect",))

    async def is_user_authorized(self):
        return self.authorized

    async def disconnect(self):
        self.calls.append(("disconnect",))


def test_non_interactive_start_uses_existing_authorized_session(monkeypatch):
    async def run():
        client = FakeClient(authorized=True)
        monkeypatch.setattr(main, "has_interactive_terminal", lambda: False)

        await main.start_telegram_client(client, "+10000000000")

        assert client.calls == [("connect",)]

    asyncio.run(run())


def test_non_interactive_start_does_not_request_a_login_code(monkeypatch):
    class WaitReached(Exception):
        pass

    async def stop_waiting(_seconds):
        raise WaitReached

    async def run():
        client = FakeClient(authorized=False)
        monkeypatch.setattr(main, "has_interactive_terminal", lambda: False)
        monkeypatch.setattr(main.asyncio, "sleep", stop_waiting)

        with pytest.raises(WaitReached):
            await main.start_telegram_client(client, "+10000000000")

        assert client.calls == [("connect",), ("disconnect",)]

    asyncio.run(run())
