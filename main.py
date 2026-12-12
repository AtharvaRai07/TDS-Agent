from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from telethon import TelegramClient, events, utils

from app.agent import TDSAgent
from app.config import ROOT_DIR, Settings
from app.llm import GroqBrain
from app.research import WebResearcher
from app.storage import Store


def configure_logging() -> None:
    logs_dir = ROOT_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(logs_dir / "agent.log", encoding="utf-8"),
        ],
    )


def has_interactive_terminal() -> bool:
    return sys.stdin.isatty()


async def start_telegram_client(client, phone: str) -> None:
    if has_interactive_terminal():
        await client.start(phone=phone or None)
        return

    await client.connect()
    if await client.is_user_authorized():
        return

    await client.disconnect()
    logging.getLogger("tds_agent").error(
        "Telegram session is not authorized. Upload an authorized session file to the "
        "persistent /app/data volume; this non-interactive worker will wait without requesting login codes."
    )
    while True:
        await asyncio.sleep(3600)


async def main() -> None:
    configure_logging()
    logger = logging.getLogger("tds_agent")
    settings = Settings.from_env()
    errors = settings.validate()
    if errors:
        raise RuntimeError("Configuration errors:\n- " + "\n- ".join(errors))

    session_path = ROOT_DIR / settings.session_name
    session_path.parent.mkdir(parents=True, exist_ok=True)
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)

    store = Store(settings.database_path)
    brain = GroqBrain(settings.groq_api_key, settings.groq_model)
    researcher = WebResearcher(settings.tavily_api_key, settings.max_search_results)

    client = TelegramClient(
        str(session_path),
        settings.telegram_api_id,
        settings.telegram_api_hash,
        connection_retries=10,
        retry_delay=5,
        auto_reconnect=True,
        flood_sleep_threshold=60,
    )

    await start_telegram_client(client, settings.telegram_phone)
    me = await client.get_me()
    bot_entity = await client.get_entity(settings.target_bot)
    bot_username = (getattr(bot_entity, "username", "") or "").lower()
    if bot_username and bot_username != settings.target_bot:
        raise RuntimeError(f"Resolved bot @{bot_username}, expected @{settings.target_bot}")

    group_entity = None
    if settings.target_group_id is not None:
        group_entity = await client.get_entity(settings.target_group_id)
    else:
        async for dialog in client.iter_dialogs():
            if (dialog.name or "").strip().casefold() == settings.target_group_title.casefold():
                group_entity = dialog.entity
                logger.info("Found P2 group %r (entity id=%s)", dialog.name, dialog.id)
                break

    # Telethon event chat IDs are marked peer IDs (-100... for supergroups).
    # entity.id is the bare channel ID, so normalize using utils.get_peer_id.
    group_peer_id = utils.get_peer_id(group_entity) if group_entity else None

    latest_bot_messages = await client.get_messages(bot_entity, limit=1)
    startup_message_id = int(latest_bot_messages[0].id) if latest_bot_messages else 0
    agent = TDSAgent(
        client, bot_entity, settings, store, brain, researcher, startup_message_id,
        group_entity=group_entity,
    )

    async def process_incoming(event, *, edited: bool = False) -> None:
        try:
            sender = await event.get_sender()
            sender_username = (getattr(sender, "username", "") or "").lower()
            event_chat_id = int(event.chat_id)

            if group_peer_id is not None and event_chat_id == int(group_peer_id):
                if not edited:
                    sender_label = (
                        getattr(sender, "username", None)
                        or getattr(sender, "first_name", None)
                        or "group member"
                    )
                    store.add_group_message(event.id, str(sender_label), event.raw_text or "")
                return

            if sender_username == settings.target_bot and event.is_private:
                await agent.handle_bot_message(event.message, edited=edited)
        except Exception:
            logger.exception("Incoming Telegram update failed (edited=%s)", edited)

    @client.on(events.NewMessage(incoming=True))
    async def on_new_message(event):
        await process_incoming(event, edited=False)

    @client.on(events.MessageEdited(incoming=True))
    async def on_edited_message(event):
        await process_incoming(event, edited=True)

    async def poll_games() -> None:
        while True:
            await asyncio.sleep(settings.poll_games_seconds)
            if agent.busy_count:
                logger.info("Skipping /games poll while an active task is being processed")
                continue
            await agent.request_games()

    logger.info("Telegram connected as %s (@%s)", me.first_name, me.username or "no username")
    logger.info("Monitoring @%s", settings.target_bot)
    if group_peer_id is not None:
        logger.info(
            "Reading P2 group context (marked chat id=%s); group posts require an explicit bot task",
            group_peer_id,
        )
    else:
        logger.warning("P2 group %r was not found. Set TARGET_GROUP_ID if its title differs.", settings.target_group_title)
    logger.info("Groq model: %s", settings.groq_model)
    logger.info(
        "AUTO_SUBMIT=%s | AUTO_OPEN_GAMES=%s | /games polling=%ss",
        settings.auto_submit, settings.auto_open_games, settings.poll_games_seconds,
    )
    logger.info("Connected. Waiting for new bot questions and game dashboards.")
    logger.info("Ignoring task messages at or before startup message %s", startup_message_id)

    await agent.request_games()
    poll_task = asyncio.create_task(poll_games(), name="games-poller")
    try:
        await client.run_until_disconnected()
    finally:
        poll_task.cancel()
        await asyncio.gather(poll_task, return_exceptions=True)
        await client.disconnect()
        logger.info("Agent stopped")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Agent stopped by user.")
