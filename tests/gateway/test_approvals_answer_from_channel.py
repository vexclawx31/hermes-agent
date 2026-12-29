"""``approvals.answer_from: channel`` in a running gateway: what the chat's own channel delivers counts, what another client
of the gateway submits into the same chat doesn't, whatever road the text takes. A real runner and session authority; the
channel is played by an adapter without a network."""

import asyncio
from contextlib import asynccontextmanager
import json
import secrets
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from approval import gate
from approval.context import _get_approval_mode
from approval.gateway_wait import _ApprovalEntry
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner, _load_gateway_config
from gateway.session_authority import initialize_session_authority
from gateway.session_busy_controls import yolo_config
from gateway.session_contract import SessionActor, SessionRef, Submission
from gateway.session_ingress_context import native_callback
from gateway.session_local import _bypass_policy
from gateway.session_managed_worker import _worker_config
from gateway.session_policy import build_policy
from gateway.session_tui_config import config_set
from hermes_constants import get_hermes_home
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_pre_gateway_dispatch_relay_reader import _acked, _inbound, _relay
from tests.waiting import async_wait_until

PERSON = "77"
KEY = "agent:main:telegram:dm:77"


def configure(**approvals):
    (get_hermes_home() / "config.yaml").write_text(
        yaml.safe_dump({"approvals": {"mode": "manual", **approvals}}), encoding="utf-8")


class PlayedChannel(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True), Platform.TELEGRAM)
        self.sent = []

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return SendResult(success=True, message_id=secrets.token_hex(4))

    async def get_chat_info(self, chat_id):
        return {"name": "Fictional", "type": "dm"}


@asynccontextmanager
async def gateway(tmp_path, monkeypatch):
    """The person's chat, open in the gateway, and another client attached to it."""
    monkeypatch.setenv("GATEWAY_ALLOWED_USERS", PERSON)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    gate.clear_session(KEY)
    home = str(get_hermes_home())
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = PlayedChannel()
    adapter.gateway_runner, runner.adapters = runner, {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id=home, instance_id="answer-from")
    runner._wire_adapter_handlers(adapter)
    client = SessionActor(profile_id=home, subject="uid:other", transport_id="other", capabilities=frozenset(
        {"session:read", "session:submit", "session:control", "session:approve"}))

    async def person(text):
        before = len(adapter.sent)
        source = adapter.build_source(chat_id=PERSON, chat_type="dm", user_id=PERSON)
        await adapter.handle_message(MessageEvent(text=text, source=source, message_id=secrets.token_hex(4)))
        await async_wait_until(lambda: len(adapter.sent) > before, what="an answer in the chat")
        return adapter.sent[-1]

    async def other(text):
        ref = SessionRef(profile_id=home, session_id=runner.session_store.lookup_by_session_key(KEY).session_id)
        receipt = await authority.submit(client, Submission(secrets.token_hex(8), ref, {"text": text}, "queue"))

        async def ended():
            return (await authority.receipt(client, ref, receipt.admission_id)).status == "terminal"
        await async_wait_until(ended, what="the other client's text to be handled")
        return ref
    try:
        yield SimpleNamespace(runner=runner, authority=authority, adapter=adapter, client=client, person=person, other=other)
    finally:
        gate._gateway_queues.pop(KEY, None)
        gate.clear_session(KEY)
        runner._shutdown_executor()
        runner.session_store.close_all_db_handles()


def waiting():
    """A request waiting in the chat, raised as its turn raises it."""
    from gateway.session_context import clear_session_vars, set_session_vars
    tokens = set_session_vars(platform="telegram", chat_id=PERSON, chat_type="dm", user_id=PERSON, session_key=KEY)
    try:
        entry = _ApprovalEntry({"command": "rm -rf build", "description": "recursive delete"})
        entry.take_origin(KEY)
    finally:
        clear_session_vars(tokens)
    gate._gateway_queues.setdefault(KEY, []).append(entry)
    return entry


@pytest.mark.asyncio
@pytest.mark.parametrize(("setting", "text", "switched_on"), [
    ("any", "/yolo", True), ("channel", "/yolo", False), ("channel", "/queue /yolo", False)])
async def test_yolo_from_another_client(tmp_path, monkeypatch, setting, text, switched_on):
    configure(answer_from=setting)
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/status")
        await chat.other(text)
        await async_wait_until(lambda: not chat.adapter._active_sessions, what="the chat to be idle")
        assert gate.is_session_yolo_enabled(KEY) is switched_on


@pytest.mark.asyncio
async def test_yolo_typed_in_the_channel_works_and_anyone_may_switch_it_off(tmp_path, monkeypatch):
    configure(answer_from="channel")
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/yolo")
        assert gate.is_session_yolo_enabled(KEY)
        await chat.other("/yolo")
        assert not gate.is_session_yolo_enabled(KEY)
        assert not chat.runner.session_store.lookup_by_session_key(KEY).yolo


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["any", "channel"])
async def test_the_yolo_and_mode_controls_of_an_attached_client(tmp_path, monkeypatch, setting):
    configure(answer_from=setting)
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/status")
        ref = SessionRef(profile_id=chat.authority.profile_id,
                         session_id=chat.runner.session_store.lookup_by_session_key(KEY).session_id)
        connection = SimpleNamespace(authority=chat.authority, actor=chat.client, subscriptions={})

        async def yolo(**value):
            return (await yolo_config(connection, ref, {"session_id": ref.session_id, "key": "yolo", **value}, True))["value"]

        async def mode(value):
            await config_set(connection, ref, {"session_id": ref.session_id, "key": "approvals.mode", "value": value})
        if setting == "any":
            assert await yolo(value="1") == "1" and await yolo() == "0" and await yolo() == "1"
            await mode("off")
            assert _get_approval_mode() == "off"
            return
        for value in ({"value": "1"}, {}):
            with pytest.raises(AuthorityRefusal) as refused:
                await yolo(**value)
            assert refused.value.reason == "permission_denied" and not gate.is_session_yolo_enabled(KEY)
        with pytest.raises(AuthorityRefusal) as refused:
            await mode("off")
        assert refused.value.reason == "permission_denied" and _get_approval_mode() == "manual"
        gate.enable_session_yolo(KEY)
        assert await yolo(value="0") == "0" and not gate.is_session_yolo_enabled(KEY)


@pytest.mark.asyncio
async def test_the_approvals_command_loosens_only_from_the_channel(tmp_path, monkeypatch):
    configure(answer_from="channel")
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/status")
        await chat.other("/approvals off")
        assert _get_approval_mode() == "manual"
        await chat.person("/approvals off")  # The other client's refusal may arrive only now, so an answer in the chat proves nothing.
        await async_wait_until(lambda: _get_approval_mode() == "off", what="the person's command to be handled")
        await chat.other("/approvals manual")
        assert _get_approval_mode() == "manual"


@pytest.mark.asyncio
@pytest.mark.parametrize(("typed", "result"), [("/approve", "once"), ("/approve always", "always"), ("/deny", "deny")])
async def test_a_typed_answer_counts_from_the_channel(tmp_path, monkeypatch, typed, result):
    configure(answer_from="channel")
    async with gateway(tmp_path, monkeypatch) as chat:
        entry = waiting()
        await chat.person(typed)
        assert entry.result == result


@pytest.mark.asyncio
async def test_a_typed_approval_from_another_client_settles_nothing(tmp_path, monkeypatch):
    configure(answer_from="channel")
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/status")
        entry = waiting()
        await chat.other("/approve")
        assert entry.result is None and gate.has_blocking_approval(KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["any", "channel"])
async def test_an_attached_client_sees_the_request_and_may_only_refuse_it(tmp_path, monkeypatch, setting):
    configure(answer_from=setting)
    async with gateway(tmp_path, monkeypatch) as chat:
        await chat.person("/status")
        await chat.other("/status")
        session_id = chat.runner.session_store.lookup_by_session_key(KEY).session_id
        controls = chat.authority.sessions[session_id].controls
        entry = waiting()
        controls.register(session_id, KEY, 1, entry.data)
        (prompt,) = controls.snapshot(session_id, 1)
        assert ("Answer in" in prompt["description"]) is (setting == "channel")
        request = entry.data["request_id"]
        if setting == "any":
            assert controls.respond(session_id, 1, request, {"choice": "once"})["status"] == "resolved"
            assert entry.result == "once"
            return
        for choice in ("once", "session", "always"):
            with pytest.raises(AuthorityRefusal) as refused:
                controls.respond(session_id, 1, request, {"choice": choice})
            assert refused.value.reason == "permission_denied" and "Answer in" in refused.value.detail
        assert entry.result is None and len(controls.snapshot(session_id, 1)) == 1
        assert controls.respond(session_id, 1, request, {"choice": "deny"})["status"] == "resolved"
        assert entry.result == "deny"


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["any", "channel"])
async def test_the_committed_input_says_where_it_came_from_only_under_channel(tmp_path, monkeypatch, setting):
    """A restart replays the committed row, so the proof is in it. Under ``any`` the row is byte for byte as before."""
    from gateway.session_envelope import restore_native
    configure(answer_from=setting)
    async with gateway(tmp_path, monkeypatch) as chat:
        monkeypatch.setattr(type(chat.authority), "_schedule", lambda self, ref: None)
        source = chat.adapter.build_source(chat_id=PERSON, chat_type="dm", user_id=PERSON)
        for proven in (True, None, False):
            event = MessageEvent(text="Hello", source=source, message_id=secrets.token_hex(4), _from_channel=proven)
            task = asyncio.ensure_future(chat.authority.admit_native(event))
            session = chat.runner.session_store

            def row():
                entry = session.lookup_by_session_key(KEY)
                rows = entry and chat.authority.persistence.admissions.list(session_id=entry.session_id, pending_only=False)
                return next((r for r in rows or [] if r.request_id == event.message_id), None)
            payload = (await async_wait_until(row, what="the committed row")).payload
            expected = proven is True and setting == "channel"
            assert ("from_channel" in payload["native_text_v1"]) is expected
            assert restore_native(payload, chat.runner)._from_channel is expected
            task.cancel()


def test_a_turn_the_gateway_made_itself_is_not_the_channels():
    source = PlayedChannel().build_source(chat_id=PERSON, chat_type="dm", user_id=PERSON)

    async def verdict(**fields):
        adapter = PlayedChannel()
        event = MessageEvent(text="/yolo", source=source, **{k: v for k, v in fields.items() if k != "synthetic"})
        event._synthetic = fields.get("synthetic", False)

        async def handler(_event):
            return None
        adapter.set_message_handler(handler)
        await adapter.handle_message(event)
        return event._from_channel
    assert asyncio.run(verdict()) is True
    assert asyncio.run(verdict(internal=True)) is False
    assert asyncio.run(verdict(synthetic=True)) is False
    assert asyncio.run(verdict(_from_channel=False)) is False  # another client's text stays that on every replay


@pytest.mark.asyncio
@pytest.mark.parametrize("word", ["yes", "no"])
async def test_a_bare_word_over_the_relay_counts_as_the_channels(tmp_path, monkeypatch, word):
    """The relay admits a person's message itself, past ``handle_message``, while the turn waits."""
    configure(answer_from="channel")
    monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "relay-user")
    async with _relay(tmp_path, monkeypatch) as (_adapter, ws, outgoing, authority, _tasks):
        runner, frame = authority.runner, _inbound("answer-" + word, text=word)
        key = "agent:main:telegram:dm:relay-chat"
        monkeypatch.setattr(runner, "_is_session_running", lambda session_key: session_key == key)
        entry = _ApprovalEntry({"command": "rm -rf build", "description": "recursive delete"})
        entry.take_origin(key)
        assert entry.authority["answer_from"] == "telegram"
        gate._gateway_queues[key] = [entry]
        try:
            await ws.send(json.dumps({"type": "inbound", "event": frame, "bufferId": "answer"}) + "\n")
            await async_wait_until(lambda: _acked(outgoing), timeout=10, what="the answer acknowledged")
            assert entry.result == {"yes": "once", "no": "deny"}[word]
        finally:
            gate._gateway_queues.pop(key, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "then"), [("any", "channel"), ("channel", "any")])
async def test_a_redelivery_after_the_setting_changed_is_the_same_message(tmp_path, monkeypatch, first, then):
    configure(answer_from=first)
    async with gateway(tmp_path, monkeypatch) as chat:
        monkeypatch.setattr(type(chat.authority), "_schedule", lambda self, ref: None)
        source = chat.adapter.build_source(chat_id=PERSON, chat_type="dm", user_id=PERSON)

        async def delivered():
            event = MessageEvent(text="Hello", source=source, message_id="same", _from_channel=True)
            with native_callback(chat.runner, event, get_hermes_home()):
                return (await chat.authority.admit_native(event)).admission_id
        admitted = await delivered()
        configure(answer_from=then)
        assert await delivered() == admitted


@pytest.mark.parametrize("bypass", [False, True])
@pytest.mark.parametrize(("before", "after"), [("any", "channel"), ("channel", "any"), ("any", None), (None, None)])
def test_a_managed_worker_follows_the_live_setting(bypass, before, after):
    home = get_hermes_home()
    configure(**({"answer_from": before} if before else {}))
    params = {"source": "cli", "cwd": str(home), "model": "m"}
    policy = (_bypass_policy({**params, "ignore_user_config": True}, private_secrets={}) if bypass
              else build_policy(params, _load_gateway_config(home / "config.yaml")))
    configure(**({"answer_from": after} if after else {}))
    config = _worker_config(SimpleNamespace(profile_id=str(home)), policy)
    assert config["approvals"].get("answer_from", "any") == (after or "any")
