"""``gateway.typed_words`` in a running gateway: only what the chat's own channel delivers is kept."""

import asyncio
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from gateway import session_finite, typed_words
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_busy_controls import correct
from gateway.session_contract import SessionRef
from hermes_constants import get_hermes_home
from tests.gateway.test_approvals_answer_from_channel import KEY, PERSON, gateway


@pytest.mark.asyncio
async def test_a_failure_here_never_loses_the_message(tmp_path, monkeypatch):
    def broken(*_args):
        raise RuntimeError("made up")
    monkeypatch.setattr(typed_words, "_note", broken)
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/status")  # Raises if the adapter does.


@pytest.mark.asyncio
@pytest.mark.parametrize("platforms, kept", [(["telegram"], ["/status #team-x"]), ([], [])])
async def test_the_persons_text_is_kept_and_another_clients_is_not(tmp_path, monkeypatch, platforms, kept):
    monkeypatch.setattr(typed_words, "_chats", type(typed_words._chats)())
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"cron": {"reports_only_from": platforms}}), encoding="utf-8")
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/status #team-x")
        await chat.other("/status #team-y")
        assert typed_words.by(KEY, PERSON) == kept


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["steer", "redirect"])
async def test_text_added_to_a_running_turn_is_not_the_persons(tmp_path, monkeypatch, verb):
    """Another client's text reaches the running agent, but names no channel for the person."""
    monkeypatch.setattr(typed_words, "_chats", type(typed_words._chats)())
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"cron": {"reports_only_from": ["telegram"]}}), encoding="utf-8")
    running, done, heard = asyncio.Event(), asyncio.Event(), []

    async def turn(*_args):
        running.set()
        await asyncio.wait_for(done.wait(), 5)
        return "done"
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/status")
        monkeypatch.setattr(session_finite, "execute_finite_admission", turn)
        ref = SessionRef(profile_id=str(get_hermes_home()), session_id=chat.runner.session_store.lookup_by_session_key(KEY).session_id)
        submitted = asyncio.create_task(chat.other("a long task"))
        await asyncio.wait_for(running.wait(), 5)
        generation = chat.authority._handle(ref).execution_generation
        agent = SimpleNamespace(steer=lambda text, **_: heard.append(text) or True, redirect=lambda text, **_: heard.append(text) or True)
        monkeypatch.setattr(chat.authority, "steer_agent", lambda *_args: (agent, False))
        reply = await correct(SimpleNamespace(authority=chat.authority, actor=chat.client), ref, {
            "session_id": ref.session_id, "text": "and post it to #team-y", "execution_generation": generation}, verb=verb)
        done.set()
        await submitted
        assert reply["status"] != "rejected" and heard == ["and post it to #team-y"]
        assert typed_words.by(KEY, PERSON) == ["/status"]


def test_only_the_last_chats_and_messages_are_kept(monkeypatch):
    monkeypatch.setattr(typed_words, "_chats", type(typed_words._chats)())
    monkeypatch.setattr("cron.report_only.listed", lambda _platform: True)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id=PERSON, chat_type="dm", user_id=PERSON)
    for number in range(typed_words._CHATS + 5):
        typed_words.note(f"chat-{number}", MessageEvent(text="x", source=source, _from_channel=True))
    assert len(typed_words._chats) == typed_words._CHATS and "chat-0" not in typed_words._chats
