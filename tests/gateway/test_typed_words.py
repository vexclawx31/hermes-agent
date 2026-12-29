"""``gateway.typed_words`` in a running gateway: only what the chat's own channel delivers is kept."""

import hermes_yaml as yaml
import pytest

from gateway import typed_words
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


def test_only_the_last_chats_and_messages_are_kept(monkeypatch):
    monkeypatch.setattr(typed_words, "_chats", type(typed_words._chats)())
    for number in range(typed_words._CHATS + 5):
        typed_words.told(f"chat-{number}", "C1")
    assert len(typed_words._chats) == typed_words._CHATS and "chat-0" not in typed_words._chats
