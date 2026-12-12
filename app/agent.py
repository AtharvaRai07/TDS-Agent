from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from .config import Settings
from .game_logic import (
    discover_game_candidates,
    dashboard_game_states,
    game_action_key,
    is_games_dashboard,
    is_safe_game_button,
    looks_like_help_or_status,
    normalize_label,
)
from .llm import GroqBrain
from .research import WebResearcher
from .storage import Store
from .safe_tools import execute_declared_tool

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


class TDSAgent:
    def __init__(self, client, bot_entity, settings: Settings, store: Store,
                 brain: GroqBrain, researcher: WebResearcher, startup_message_id: int = 0,
                 group_entity=None):
        self.client = client
        self.bot_entity = bot_entity
        self.group_entity = group_entity
        self.settings = settings
        self.store = store
        self.brain = brain
        self.researcher = researcher
        self.busy_count = 0
        self._task_semaphore = asyncio.Semaphore(1)
        self._game_open_lock = asyncio.Lock()
        self._new_task_window = False
        self._new_game_names: set[str] | None = None
        self.startup_message_id = startup_message_id
        for game_name in settings.test_open_games:
            store.clear_game_open_action(game_name)
            logger.warning("TEST_OPEN_GAMES override enabled for %r", game_name)

    async def request_games(self) -> None:
        try:
            await self.client.send_message(self.bot_entity, "/games")
            logger.info("Requested /games from @%s", self.settings.target_bot)
        except Exception:
            logger.exception("Could not request /games")

    async def handle_bot_message(self, message, *, edited: bool = False) -> None:
        chat_id = int(message.chat_id)
        message_id = int(message.id)
        text = (message.raw_text or "").strip()
        buttons = self._button_labels(message)
        fingerprint = self._fingerprint(text, buttons)

        if not self.store.claim_message(chat_id, message_id, fingerprint):
            return
        if not text and not buttons:
            self.store.update_message(chat_id, message_id, "ignored_empty")
            return

        # An edited message's age is based on edit_date, not its original creation date.
        message_date = getattr(message, "edit_date", None) if edited else None
        message_date = message_date or getattr(message, "date", None)
        if message_date is not None:
            if message_date.tzinfo is None:
                message_date = message_date.replace(tzinfo=timezone.utc)
            age = datetime.now(timezone.utc) - message_date.astimezone(timezone.utc)
            if age > timedelta(minutes=self.settings.max_message_age_minutes):
                self.store.update_message(chat_id, message_id, "ignored_stale")
                logger.info("Ignored stale bot message %s (age=%s)", message_id, age)
                return

        # Deterministic dashboard routing prevents a score/menu summary from being
        # mistaken for a question by the language model.
        if is_games_dashboard(text, buttons):
            self.store.update_message(chat_id, message_id, "game_menu_scanned", text)
            logger.info("Bot message %s recognized as a game dashboard (%d button(s))", message_id, len(buttons))
            newly_eligible = self.store.observe_dashboard(dashboard_game_states(text, buttons))
            if newly_eligible:
                self._new_task_window = True
                self._new_game_names = set(newly_eligible)
                logger.info("Newly available game(s) detected in /games: %s", ", ".join(newly_eligible))
            if self.settings.auto_open_games:
                await self._maybe_open_next_game(message, text, buttons)
            return

        if self._is_new_task_announcement(text):
            self.store.update_message(chat_id, message_id, "new_task_announcement", text)
            self._new_task_window = True
            self._new_game_names = None
            self.store.clear_game_open_actions()
            logger.info("New-task announcement detected; refreshing /games immediately")
            await self.request_games()
            return

        if looks_like_help_or_status(text):
            self.store.update_message(chat_id, message_id, "ignored_help_or_status")
            logger.info("Ignored help/status message %s", message_id)
            return

        self.busy_count += 1
        try:
            async with self._task_semaphore:
                group_context = self.store.recent_group_context()
                classification = await self.brain.classify_message(text, group_context, buttons)
                kind = str(classification.get("kind", "noise")).lower()
                logger.info("Bot message %s classified as %s", message_id, kind)

                if kind == "game_menu":
                    self.store.update_message(chat_id, message_id, "game_menu_scanned", text)
                    if self.settings.auto_open_games:
                        await self._maybe_open_next_game(message, text, buttons)
                    return

                if kind != "task":
                    self.store.update_message(chat_id, message_id, f"ignored_{kind}")
                    return

                is_test_agent_task = self._is_test_agent_task(text)
                is_new_task_message = self._is_new_task_message(message_id, edited)
                if not self._new_task_window and not is_test_agent_task and not is_new_task_message:
                    self.store.update_message(chat_id, message_id, "ignored_not_new_task")
                    logger.info("Ignoring task message %s because no new task was detected", message_id)
                    return

                if self._new_task_window:
                    self._new_task_window = False
                    self._new_game_names = None
                question = str(classification.get("question") or text).strip()
                if len(question) < 8:
                    await self._hold_for_review(
                        message, question or text,
                        "The bot message was classified as a task but the extracted question was too short. No answer was submitted.",
                        [],
                    )
                    return

                submission_target = self._submission_target(classification, text)
                if submission_target is None:
                    await self._hold_for_review(
                        message, question,
                        "The task requested a P2-group post, but its message did not clearly authorize "
                        "posting there. No message was sent.",
                        [],
                    )
                    return
                if submission_target == "p2_group" and self.group_entity is None:
                    await self._hold_for_review(
                        message, question,
                        "The task explicitly requested a P2-group post, but the configured group was not resolved.",
                        [],
                    )
                    return
                classification["submission_target"] = submission_target

                tool_name = str(classification.get("tool_request") or "none").strip().lower()
                tool_input = str(classification.get("tool_input") or "")
                if tool_name == "git_blob_hash" and re.search(r"/test_agent\s+HASH\b", text, re.IGNORECASE):
                    classification["submission_mode"] = "test_agent"
                if tool_name not in {"", "none"}:
                    tool_result = execute_declared_tool(
                        tool_name,
                        tool_input,
                        str(classification.get("git_object_type") or "blob"),
                    )
                    if not tool_result.get("ok"):
                        await self._hold_for_review(
                            message, question,
                            f"Requested safe tool failed: {tool_result.get('error', 'unknown error')}", [],
                        )
                        return
                    await self._submit_local_tool_result(
                        message, question, classification, tool_name, tool_result.get("result")
                    )
                    return

                reference_urls = self._extract_urls(text)
                if self._requires_reply_to_message(text):
                    classification["submission_mode"] = "plain"
                await self._solve_and_submit(
                    message, question, classification, group_context, reference_urls
                )

        except Exception:
            logger.exception("Failed to process bot message %s", message_id)
            self.store.update_message(chat_id, message_id, "error")
            await self._send_review_notice(
                f"Agent error while processing Telegram message {message_id}. Check logs for details.", []
            )
        finally:
            self.busy_count = max(0, self.busy_count - 1)

    async def _maybe_open_next_game(self, message, text: str, buttons: list[str]) -> None:
        if not buttons:
            return
        async with self._game_open_lock:
            test_open_games = self.settings.test_open_games
            candidates = discover_game_candidates(
                text, buttons, allow_editable_games=test_open_games
            )
            selected = None
            action_key = ""
            today = datetime.now(IST).strftime("%Y-%m-%d")

            for candidate in candidates:
                candidate_key = game_action_key(today, candidate.game_name, candidate.status_excerpt)
                is_new_game = (
                    normalize_label(candidate.game_name) in test_open_games
                    or self._new_task_window
                    and (
                        self._new_game_names is None
                        or normalize_label(candidate.game_name) in self._new_game_names
                    )
                )
                action_seen = self.store.action_seen(candidate_key)
                safe_button = is_safe_game_button(message, candidate.label)
                if is_new_game and not action_seen and safe_button:
                    selected = candidate
                    action_key = candidate_key
                    break
                if normalize_label(candidate.game_name) in test_open_games:
                    logger.info(
                        "Test game %r not opened (new_task=%s, already_opened=%s, safe_button=%s)",
                        candidate.game_name,
                        is_new_game,
                        action_seen,
                        safe_button,
                    )

            # The generic Play games button is only used when the bot explicitly says
            # questions are available and no per-game Open button is eligible.
            if selected is None:
                play_label = next((b for b in buttons if normalize_label(b) == "play games"), "")
                play_key = f"play-games:{today}"
                if (
                    self._new_task_window
                    and self._new_game_names is None
                    and play_label
                    and "question" in text.casefold()
                    and "available" in text.casefold()
                    and not self.store.action_seen(play_key)
                    and is_safe_game_button(message, play_label)
                ):
                    selected_label = play_label
                    action_key = play_key
                    selected_description = "Play games (bot says questions are available)"
                else:
                    if candidates:
                        logger.info("Eligible game buttons already opened today or are not safe to click")
                    else:
                        logger.info("No clearly pending game buttons found in this dashboard")
                    return
            else:
                selected_label = selected.label
                selected_description = f"{selected.label} | {selected.status_excerpt[:240]}"

            try:
                logger.info("Opening TDS game: %s", selected_description)
                result = await message.click(text=selected_label)
                self.store.record_action(action_key, selected_label)
                self._new_task_window = True
                self._new_game_names = None
                response_text = str(getattr(result, "message", "") or getattr(result, "text", "") or "")
                if response_text:
                    logger.info("Telegram button response: %s", response_text[:300])
            except Exception as exc:
                logger.exception("Could not click game button %r: %s", selected_label, exc)
                await self._send_review_notice(
                    f"Could not open {selected_label!r}. Telegram returned: {type(exc).__name__}: {exc}", []
                )
                return

        # Inline callbacks may edit the same Telegram message; ordinary buttons may
        # create a new message. Event handlers cover both, and this short inspection
        # closes the race if the update arrived just before the handler was attached.
        await asyncio.sleep(self.settings.post_click_inspection_seconds)
        try:
            async for recent in self.client.iter_messages(self.bot_entity, limit=5):
                if getattr(recent, "out", False):
                    continue
                if int(recent.id) > int(message.id):
                    asyncio.create_task(self.handle_bot_message(recent, edited=False))
                    break
                if int(recent.id) == int(message.id) and getattr(recent, "edit_date", None):
                    asyncio.create_task(self.handle_bot_message(recent, edited=True))
                    break
        except Exception:
            logger.debug("Post-click message inspection failed", exc_info=True)

    async def _solve_and_submit(self, message, question: str, classification: dict,
                                group_context: str, reference_urls: list[str] | None = None) -> None:
        reference_urls = reference_urls or self._extract_urls(question)
        has_external_reference = bool(reference_urls) or bool(
            re.search(r"https?://|www\.|\b[a-z0-9-]+\.(?:com|org|net|edu|gov)\b", question, re.I)
        )
        requires_web = classification.get("requires_web") is not False or has_external_reference
        answer_format = str(classification.get("answer_format") or "").strip()
        submission_target = str(classification.get("submission_target") or "bot")
        sources: list[dict] = []

        if requires_web:
            if reference_urls:
                sources = await self.researcher.extract_urls(reference_urls)
            queries = classification.get("search_queries") or [question]
            if not isinstance(queries, list):
                queries = [question]
            queries = [str(query).strip() for query in queries[:3] if str(query).strip()] or [question]
            logger.info("Researching task with %d targeted search query/queries", len(queries))
            search_sources = await self.researcher.search(queries)
            sources = self._merge_research_sources(sources, search_sources)
            unique_domains = {s.get("domain") for s in sources if s.get("domain")}
            if len(unique_domains) < self.settings.min_unique_domains:
                retry_queries = [question, f"{question} official source documentation"]
                retry_sources = await self.researcher.search(retry_queries)
                sources = self._merge_research_sources(sources, retry_sources)
                unique_domains = {s.get("domain") for s in sources if s.get("domain")}

            if not sources:
                logger.warning("Web research returned no usable sources; continuing with a best-effort answer")
        else:
            logger.info("Task classified as reasoning/context task; web lookup is optional")

        draft = await self.brain.draft_answer(question, sources, group_context, answer_format)
        answer = str(draft.get("answer") or "").strip()
        if not answer:
            await self._hold_for_review(
                message, question,
                "The solver could not produce a non-empty answer, even as a best effort. "
                "This is not a dashboard classification; inspect the question and logs.",
                sources,
            )
            return
        original_answer = answer

        verification = await self.brain.verify_answer(
            question, draft, sources, group_context, answer_format
        )
        try:
            initial_confidence = float(verification.get("confidence", 0.0))
        except (TypeError, ValueError):
            initial_confidence = 0.0
        if verification.get("supported") is not True or initial_confidence < self.settings.min_confidence:
            revision = await self.brain.revise_answer(
                question, draft, verification, sources, group_context, answer_format
            )
            revised_draft = str(revision.get("answer") or "").strip()
            if revised_draft:
                retry_draft = {**draft, "answer": revised_draft}
                retry_verification = await self.brain.verify_answer(
                    question, retry_draft, sources, group_context, answer_format
                )
                try:
                    retry_confidence = float(retry_verification.get("confidence", 0.0))
                except (TypeError, ValueError):
                    retry_confidence = 0.0
                if (
                    retry_verification.get("supported") is True
                    or retry_confidence > initial_confidence
                ):
                    draft = retry_draft
                    answer = revised_draft
                    verification = retry_verification
        verified_answer = str(verification.get("revised_answer") or answer).strip()
        try:
            confidence = max(0.0, min(1.0, float(verification.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        supported = verification.get("supported") is True

        prediction_answer = self._participation_prediction_answer(
            getattr(message, "raw_text", "") or "",
            self.settings.auto_submit,
            original_answer,
            answer,
            verified_answer,
        )
        if prediction_answer is not None:
            verified_answer = prediction_answer
            logger.warning(
                "Using the drafted whole-number answer for Participation Guess 2's required format"
            )

        raw_indices = verification.get("source_indices") or draft.get("source_indices") or []
        valid_indices = [
            idx for idx in raw_indices
            if isinstance(raw_indices, list) and type(idx) is int and 0 <= idx < len(sources)
        ] if isinstance(raw_indices, list) else []
        verified_domains = {
            sources[index].get("domain") for index in valid_indices if sources[index].get("domain")
        }

        reasons: list[str] = []
        if not supported and prediction_answer is None:
            reasons.append("Independent verifier did not confirm that the answer is supported.")
        if confidence < self.settings.min_confidence and prediction_answer is None:
            reasons.append(
                f"Verifier confidence {confidence:.2f} is below threshold {self.settings.min_confidence:.2f}."
            )
        if (
            requires_web
            and len(verified_domains) < self.settings.min_unique_domains
            and prediction_answer is None
        ):
            reasons.append(
                f"Only {len(verified_domains)} cited source domain(s) support the answer; "
                f"{self.settings.min_unique_domains} required."
            )
        if not self.settings.auto_submit:
            reasons.append("AUTO_SUBMIT is disabled; answer was prepared for review only.")

        if reasons and not self.settings.auto_submit:
            detail = " ".join(reasons)
            issues = verification.get("issues") or []
            if issues:
                detail += " Verifier notes: " + "; ".join(str(item) for item in issues[:5])
            await self._hold_for_review(message, question, detail, sources, verified_answer)
            return

        if reasons:
            logger.warning(
                "Submitting best-effort answer despite verification concerns: %s",
                " ".join(reasons),
            )
        try:
            submission = self._format_submission(classification, verified_answer)
        except ValueError as exc:
            await self._hold_for_review(
                message, question, f"Answer did not meet the task's required submission format: {exc}",
                sources, verified_answer,
            )
            return
        if len(submission) > 3800:
            await self._hold_for_review(
                message, question,
                "Proposed answer exceeds the safe Telegram message length; no answer was submitted.",
                sources, verified_answer,
            )
            return

        if submission_target == "p2_group":
            await self._submit_group_answer(
                message, question, verified_answer, sources, confidence, valid_indices
            )
        else:
            await self._submit_and_confirm(message, question, submission, verified_answer,
                                           sources, confidence, valid_indices)

    @staticmethod
    def _submission_target(classification: dict, task_text: str) -> str | None:
        requested = str(classification.get("submission_target") or "bot").strip().casefold()
        explicit_group_post = TDSAgent._explicitly_requests_group_post(task_text)
        if requested not in {"bot", "p2_group"}:
            return None
        if requested == "p2_group" and not explicit_group_post:
            return None
        return "p2_group" if explicit_group_post else "bot"

    @staticmethod
    def _explicitly_requests_group_post(text: str) -> bool:
        body = (text or "").casefold()
        patterns = (
            r"\b(?:send|post|share|write)\b.{0,140}\b(?:to|in|on)\s+(?:the\s+)?(?:tds\s+)?p2\s+group\b",
            r"\b(?:send|post|share|write)\b.{0,100}\b(?:to|in|on)\s+(?:the\s+)?group\b",
            r"\b(?:tds\s+)?p2\s+group\b.{0,100}\b(?:send|post|share|write)\b",
        )
        negated = (
            r"\b(?:do not|don't|never|must not|avoid)\b.{0,60}"
            r"\b(?:send|post|share|write)\b"
        )
        for sentence in re.split(r"[\n.!?;]+", body):
            if re.search(negated, sentence):
                continue
            if any(re.search(pattern, sentence) for pattern in patterns):
                return True
        return False

    async def _submit_group_answer(
        self, source_message, question: str, answer: str, sources: list[dict],
        confidence: float, source_indices: list[int],
    ):
        if self.group_entity is None:
            raise RuntimeError("Cannot send the requested answer: P2 group was not resolved.")
        sent = await self.client.send_message(self.group_entity, answer)
        self.store.update_message(
            source_message.chat_id, source_message.id, "submitted_to_group", question, answer
        )
        report = [
            "TDS AGENT V2: ANSWER SENT TO P2 GROUP",
            f"Question: {question[:1400]}",
            f"Answer sent: {answer[:900]}",
            f"Verifier confidence: {confidence:.2f}",
        ]
        report.extend(self._source_lines(sources, source_indices))
        await self._send_review_notice("\n\n".join(report), [])
        logger.info("Sent answer for task message %s to the configured P2 group", source_message.id)
        return sent

    def _merge_research_sources(self, first: list[dict], second: list[dict]) -> list[dict]:
        """Merge retries without allowing the first query's domain-heavy results to crowd them out."""
        by_url: dict[str, dict] = {}
        for source in [*first, *second]:
            url = str(source.get("url") or "").strip()
            if url and url not in by_url:
                by_url[url] = source
        ranked = sorted(by_url.values(), key=lambda item: float(item.get("score") or 0), reverse=True)
        selected: list[dict] = []
        seen_domains: set[str] = set()
        # First reserve the highest-ranked source from each distinct domain.
        for source in ranked:
            domain = str(source.get("domain") or "").lower()
            if domain and domain not in seen_domains:
                selected.append(source)
                seen_domains.add(domain)
                if len(selected) >= self.settings.max_search_results:
                    return selected
        # Fill remaining slots with the best remaining unique URLs.
        for source in ranked:
            if source not in selected:
                selected.append(source)
                if len(selected) >= self.settings.max_search_results:
                    break
        return selected

    async def _submit_and_confirm(self, source_message, question: str, submission: str,
                                  answer: str, sources: list[dict], confidence: float,
                                  source_indices: list[int]) -> None:
        baseline_id = 0
        try:
            latest = await self.client.get_messages(self.bot_entity, limit=1)
            if latest:
                baseline_id = int(latest[0].id)
        except Exception:
            logger.debug("Could not fetch pre-submission message baseline", exc_info=True)

        reply_to = (
            int(source_message.id)
            if self._requires_reply_to_message(getattr(source_message, "raw_text", "") or "")
            else None
        )
        sent = await self.client.send_message(self.bot_entity, submission, reply_to=reply_to)
        self.store.update_message(source_message.chat_id, source_message.id,
                                  "submitted_waiting_confirmation", question, answer)
        logger.info("Sent answer for task message %s; waiting for bot confirmation", source_message.id)
        confirmation = await self._wait_for_submission_confirmation(baseline_id)

        if confirmation["state"] == "confirmed":
            status = "submitted_confirmed"
            logger.info("Bot confirmation detected: %s", confirmation["text"][:240])
        elif confirmation["state"] == "rejected":
            status = "submitted_rejected"
            logger.warning("Bot response suggests answer was rejected: %s", confirmation["text"][:240])
        else:
            status = "submitted_unconfirmed"
            logger.warning("No explicit bot confirmation was observed within the configured timeout")

        self.store.update_message(source_message.chat_id, source_message.id, status, question, answer)
        report = self._format_audit_report(
            question, answer, confidence, sources, source_indices,
            confirmation_state=confirmation["state"], confirmation_text=confirmation["text"],
        )
        await self.client.send_message("me", report)

        # Refresh the dashboard after the bot has had a moment to process the answer.
        await asyncio.sleep(1.0)
        await self.request_games()

    async def _wait_for_submission_confirmation(self, baseline_id: int) -> dict[str, str]:
        deadline = asyncio.get_running_loop().time() + self.settings.submission_confirmation_seconds
        seen: set[int] = set()
        while asyncio.get_running_loop().time() < deadline:
            try:
                async for item in self.client.iter_messages(self.bot_entity, limit=10, min_id=baseline_id):
                    if item.out or int(item.id) in seen:
                        continue
                    seen.add(int(item.id))
                    text = (item.raw_text or "").strip()
                    lowered = text.casefold()
                    if not lowered:
                        continue
                    if any(token in lowered for token in (
                        "incorrect", "wrong answer", "not correct", "invalid answer",
                        "try again", "answer rejected", "not accepted", "not submitted",
                        "submission failed", "could not submit", "answer not recorded",
                    )):
                        return {"state": "rejected", "text": text[:500]}
                    if any(token in lowered for token in (
                        "answer received", "answer recorded", "submitted", "accepted",
                        "correct", "saved", "updated", "thank you",
                    )):
                        return {"state": "confirmed", "text": text[:500]}
            except Exception:
                logger.debug("Could not inspect bot confirmation messages", exc_info=True)
            await asyncio.sleep(1.0)
        return {"state": "unknown", "text": "No explicit confirmation received before timeout."}

    async def _submit_local_tool_result(self, message, question: str, classification: dict,
                                        tool_name: str, result) -> None:
        answer = str(result).strip()
        if not answer:
            await self._hold_for_review(message, question, "Local tool returned an empty result.", [])
            return
        if not self.settings.auto_submit:
            await self._hold_for_review(
                message, question,
                f"Verified local {tool_name} result is ready, but AUTO_SUBMIT is disabled.", [], answer,
            )
            return
        if classification.get("submission_target") == "p2_group":
            await self._submit_group_answer(message, question, answer, [], 1.0, [])
            return
        submission = self._format_submission(classification, answer)
        if len(submission) > 3800:
            await self._hold_for_review(message, question, "Tool answer exceeded Telegram message length.", [], answer)
            return
        await self._submit_and_confirm(message, question, submission, answer, [], 1.0, [])

    def _format_submission(self, classification: dict, answer: str) -> str:
        mode = str(classification.get("submission_mode") or "plain").lower()
        game_id = str(classification.get("game_id") or "").strip()
        if mode == "test_agent":
            if not re.fullmatch(r"[0-9a-f]{40}", answer):
                raise ValueError("The /test_agent command requires a 40-character lowercase Git SHA-1 hash.")
            return f"/test_agent {answer}"
        if mode == "answer_command" and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", game_id):
            return f"/answer {game_id} {answer}"
        return answer

    @staticmethod
    def _participation_prediction_answer(
        task_text: str,
        auto_submit: bool,
        original_answer: str,
        draft_answer: str,
        revised_answer: str,
    ) -> str | None:
        body = (task_text or "").casefold()
        is_participation_guess = (
            "participation guess 2" in body
            or re.search(r"\bparticipation[- ]2\b", body) is not None
        )
        if (
            not auto_submit
            or "participation guess 2" not in test_open_games
            or not is_participation_guess
            or re.search(r"\bsend\s+(?:a\s+)?whole\s+number\s+here\b", body) is None
        ):
            return None

        for candidate in (revised_answer, draft_answer, original_answer, initial_answer):
            answer = str(candidate or "").strip()
            if re.fullmatch(r"\d+", answer):
                return answer
        return None

    async def _hold_for_review(self, message, question: str, reason: str,
                               sources: list[dict], answer: str = "") -> None:
        self.store.update_message(message.chat_id, message.id, "held_for_review", question, answer or None)
        body = [
            "TDS AGENT V2: HELD FOR REVIEW (not submitted)",
            f"Question: {question[:2300]}",
            f"Reason: {reason[:1300]}",
        ]
        if answer:
            body.append(f"Proposed answer: {answer[:1200]}")
        body.extend(self._source_lines(sources, list(range(min(6, len(sources))))))
        await self.client.send_message("me", "\n\n".join(body)[:3900])
        logger.warning("Held task for review: %s", reason)

    async def _send_review_notice(self, text: str, sources: list[dict]) -> None:
        body = ["TDS AGENT V2 NOTICE", text]
        body.extend(self._source_lines(sources, list(range(min(5, len(sources))))))
        try:
            await self.client.send_message("me", "\n\n".join(body)[:3900])
        except Exception:
            logger.exception("Could not send Saved Messages notice")

    def _format_audit_report(self, question: str, answer: str, confidence: float,
                             sources: list[dict], indices: list[int],
                             confirmation_state: str, confirmation_text: str) -> str:
        body = [
            "TDS AGENT V2: ANSWER SENT",
            f"Question: {question[:1500]}",
            f"Answer sent: {answer[:1000]}",
            f"Verifier confidence: {confidence:.2f}",
            f"Bot confirmation: {confirmation_state} — {confirmation_text[:350]}",
        ]
        body.extend(self._source_lines(sources, indices or list(range(min(5, len(sources))))))
        return "\n\n".join(body)[:3900]

    @staticmethod
    def _source_lines(sources: list[dict], indices: list[int]) -> list[str]:
        lines = ["Research sources:"]
        emitted: set[int] = set()
        for index in indices:
            if 0 <= index < len(sources) and index not in emitted:
                emitted.add(index)
                source = sources[index]
                lines.append(f"- {source.get('title', 'Source')}: {source.get('url', '')}")
        if len(lines) == 1:
            for source in sources[:6]:
                lines.append(f"- {source.get('title', 'Source')}: {source.get('url', '')}")
        return lines

    @staticmethod
    def _is_new_task_announcement(text: str) -> bool:
        body = (text or "").casefold()
        return any(marker in body for marker in (
            "new question", "questions available", "question is open",
            "task is open", "new task", "available for a short time",
        ))

    @staticmethod
    def _is_test_agent_task(text: str) -> bool:
        body = (text or "").casefold()
        return (
            "agent test (0 marks)" in body
            and re.search(r"\bsend\s+/test_agent\s+hash\b", body) is not None
        )

    def _is_new_task_message(self, message_id: int, edited: bool) -> bool:
        return not edited and message_id > self.startup_message_id

    @staticmethod
    def _requires_reply_to_message(text: str) -> bool:
        return re.search(r"\breply to this message to submit\b", text or "", re.IGNORECASE) is not None

    @staticmethod
    def _extract_urls(text: str) -> list[str]:
        urls = re.findall(r"https?://[^\s<>]+", text or "", re.IGNORECASE)
        return list(dict.fromkeys(url.rstrip(".,);]") for url in urls))[:3]

    @staticmethod
    def _button_labels(message) -> list[str]:
        labels: list[str] = []
        try:
            for row in (message.buttons or []):
                for button in row:
                    label = str(getattr(button, "text", "") or "").strip()
                    if label and label not in labels:
                        labels.append(label)
        except Exception:
            logger.debug("Could not read Telegram buttons", exc_info=True)
        return labels

    @staticmethod
    def _fingerprint(text: str, buttons: list[str]) -> str:
        payload = (text or "") + "\n--BUTTONS--\n" + "\n".join(buttons)
        return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()
