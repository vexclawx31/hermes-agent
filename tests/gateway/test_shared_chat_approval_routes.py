"""``approvals.shared_chat_redirect`` and ``shared_chat_trusted``: the two ways out of ``shared_chat_mode: deny``.

The turn runs in a group (or a Slack channel) as a real gateway turn binds it; the gate, the wait, the send and the
``/approve`` / ``/deny`` handlers are the real ones. Only the platform adapters are fakes that record what each chat
received. Throughout: no chat but the requester's own may learn what the step was, and nobody else can release it.
"""

import asyncio
import contextvars
import json
import re
import threading
import time
from datetime import datetime
from types import SimpleNamespace

import pytest
import yaml

from approval import context as approval_context, gate, shared_chat
from gateway import session_context
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.platforms.base import SendResult
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionEntry, SessionSource

SECRET = "mole-on-his-back-4471"
COMMAND = f"sudo systemctl restart nginx  # {SECRET}"
GROUP, GROUP_2 = "-100111", "-100222"
ALICE, BOB = "1001", "1002"
REDIRECT = {"shared_chat_mode": "deny", "shared_chat_redirect": "private"}


class TextAdapter:
    """A platform without approval buttons, like WhatsApp: every send is recorded per chat."""
    typed_command_prefix = "/"
    splits_long_messages = True
    MAX_MESSAGE_LENGTH = 4096

    def __init__(self, fail_for=()):
        self.sent, self.typing, self.fail_for = [], [], set(fail_for)

    async def send(self, chat_id, content, metadata=None, **_):
        if chat_id in self.fail_for:
            return SimpleNamespace(success=False, error="blocked", message_id=None)
        self.sent.append((chat_id, content))
        return SimpleNamespace(success=True, message_id=str(len(self.sent)))

    def to(self, chat_id):
        return [text for chat, text in self.sent if chat == chat_id]

    def pause_typing_for_chat(self, chat_id):
        self.typing.append(("pause", chat_id))

    def resume_typing_for_chat(self, chat_id):
        self.typing.append(("resume", chat_id))

    def message_len_fn_for_chat(self, _chat_id):
        return len

    def max_message_length_for_chat(self, _chat_id):
        return self.MAX_MESSAGE_LENGTH


def _source(chat_id, user_id, chat_type="group", platform=Platform.TELEGRAM, **extra):
    return SessionSource(platform=platform, chat_id=chat_id, chat_type=chat_type, user_id=user_id,
                         user_name=f"user-{user_id}", **extra)


def _entry(source, key=None):
    now = datetime.now()
    return SessionEntry(session_key=key or f"k:{source.chat_id}", session_id=f"s:{source.chat_id}", created_at=now,
                        updated_at=now, origin=source, platform=source.platform, chat_type=source.chat_type)


class Gateway:
    """A runner with real command handlers, a live event loop in its own thread, and fake adapters."""

    def __init__(self, approvals, sources=(), adapter=None, platform=Platform.TELEGRAM):
        from gateway.run import GatewayRunner
        from hermes_constants import get_hermes_home
        (get_hermes_home() / "config.yaml").write_text(
            yaml.safe_dump({"approvals": {"mode": "manual", "timeout": 1, **approvals}}), encoding="utf-8")
        self.platform, self.adapter = platform, adapter or TextAdapter()
        runner = self.runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig(platforms={platform: PlatformConfig(enabled=True, token="***")})
        runner.adapters = {platform: self.adapter}
        runner._running_agents, runner._background_tasks = {}, set()
        self.admitted = lambda _source: True
        runner._is_user_authorized_for_source = lambda source: self.admitted(source)
        runner._peek_session_state = lambda _key: None
        self.entries = [_entry(source) for source in sources]
        runner.session_store = SimpleNamespace(list_sessions=lambda: list(self.entries))
        runner._session_key_for_source = lambda source: f"k:{source.chat_id}"

        async def confirmed(_event, text, _kind):
            return text
        runner._deliver_approval_confirmation = confirmed
        self.loop = runner._gateway_loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        self.loop.close()

    def turn(self, source, work, actor=None, owner=None):
        """Run *work* as the agent thread of a turn from *source*. Returns ``(thread, results)``."""
        key, results = f"k:{source.chat_id}", []
        turn = object.__new__(TurnRunner)
        turn._ctx = SimpleNamespace(session_key=key, source=source, _status_adapter=self.adapter,
                                    _status_chat_id=source.chat_id, _status_thread_metadata=None)
        turn._runner, turn._approval_owner = self.runner, owner
        turn._schedule = lambda coro, _label: asyncio.run_coroutine_threadsafe(coro, self.loop)
        turn._close_native_stream_boundary = lambda _why: None

        def body():
            session_context.set_session_vars(
                platform=source.platform.value, chat_id=source.chat_id, chat_type=source.chat_type,
                user_id=source.user_id, user_name=source.user_name, session_key=key,
                **({} if actor is None else {"actor_id": actor}))
            gate.register_gateway_notify(key, turn._approval_notify_sync)
            try:
                results.append(work())
            finally:
                gate.unregister_gateway_notify(key)
        thread = threading.Thread(target=contextvars.Context().run, args=(body,), daemon=True)
        thread.start()
        return thread, results

    def say(self, text, source, later=0.0, **fields):
        """*later*: as if it was sent that many seconds from now. None: an ordinary message for the agent."""
        at = time.time() + later
        event = MessageEvent(**{"text": text, "source": source, "message_id": "m", "_received_at": at,
                                "timestamp": datetime.fromtimestamp(at), **fields})
        if (taken := asyncio.run_coroutine_threadsafe(self.intercepted(event), self.loop).result(10)) is not None:
            return taken
        if not text.startswith("/"):
            return None
        handler = (self.runner._handle_approve_command if text.startswith("/approve")
                   else self.runner._handle_deny_command)
        return asyncio.run_coroutine_threadsafe(handler(event), self.loop).result(10)


    async def intercepted(self, event):
        """The prompts of a chat that read ``/approve`` before its handler does, in the real order."""
        key = f"k:{event.source.chat_id}"
        return (self.runner._hm_update_prompt_reply(event, key)
                or await self.runner._hm_slash_confirm_reply(event, key) or self.runner._hm_private_approval_reply(event))


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    for var in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(session_context, "_session_context_engaged", session_context._session_context_engaged)
    gate._gateway_queues.clear()
    gate._session_approved.clear()
    made = []

    def make(*args, **kwargs):
        made.append(Gateway(*args, **kwargs))
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: made[-1].runner)
        return made[-1]
    yield make
    gate._gateway_queues.clear()
    for one in made:
        one.close()


def _guard(command=COMMAND):
    return lambda: gate.check_all_command_guards(command, "local")


def _side_by_side(*works):
    """The steps of one turn that run at the same time, each in its own thread with the turn's context."""
    def run():
        results = [None] * len(works)

        def one(at, work):
            results[at] = work()
        threads = [threading.Thread(target=contextvars.copy_context().run, args=(one, at, work), daemon=True)
                   for at, work in enumerate(works)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(8)
        return results
    return run


def _until(check, seconds=8):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if found := check():
            return found
        time.sleep(0.01)
    raise AssertionError("it did not happen in time")


def _done(thread, results, seconds=8):
    thread.join(seconds)
    assert not thread.is_alive() and len(results) == 1
    return results[0]


def _code(text):
    return text.split("/approve ")[1][:4]


ALICE_DM = _source(ALICE, ALICE, "dm")
IN_GROUP = _source(GROUP, ALICE)


def _nothing_leaked(adapter, *chats):
    for chat in chats:
        for text in adapter.to(chat):
            assert SECRET not in text and "systemctl" not in text and "approve" not in text.lower()


# ── Groups: the private chat ────────────────────────────────────────────────────────────────

def test_the_request_goes_to_the_requester_and_their_ok_runs_the_step(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    prompt = _until(lambda: gw.adapter.to(ALICE))[0]
    assert COMMAND in prompt and "10 minutes" in prompt
    assert "session" not in prompt and "always" not in prompt
    _until(lambda: gw.adapter.to(GROUP))
    assert gw.adapter.to(GROUP) == [shared_chat.NEUTRAL_LINE]
    assert "Approved" in gw.say(f"/approve {_code(prompt)}", ALICE_DM)
    assert _done(thread, results)["approved"] is True
    _nothing_leaked(gw.adapter, GROUP)
    assert gate._gateway_queues == {} and gate._session_approved.get(f"k:{GROUP}") in (None, set())
    _until(lambda: ("resume", GROUP) in gw.adapter.typing)


@pytest.mark.parametrize("text", ["/approve {code}", "/approve `{low}`"])
def test_ways_to_say_yes(gateway, text):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    gw.say(text.format(code=code, low=code.lower()), ALICE_DM)
    assert _done(thread, results)["approved"] is True


def test_a_refusal_tells_the_model_nothing_it_could_repeat(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    assert "Refused" in gw.say(f"/deny {code} because of {SECRET}", ALICE_DM)
    result = _done(thread, results)
    assert result["approved"] is False and result["message"] == shared_chat.NOT_APPROVED
    assert SECRET not in repr(result) and "systemctl" not in repr(result)
    _nothing_leaked(gw.adapter, GROUP)


def test_no_answer_in_time(gateway, monkeypatch):
    monkeypatch.setattr(shared_chat, "private_timeout_s", lambda: 1)
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    result = _done(thread, results)
    assert result["approved"] is False and result["message"] == shared_chat.NOT_APPROVED
    _until(lambda: shared_chat.EXPIRED_LINE in gw.adapter.to(ALICE))
    assert gw.adapter.to(GROUP) == [shared_chat.NEUTRAL_LINE]
    assert "No request" in gw.say(f"/approve {code}", ALICE_DM)


@pytest.mark.parametrize("text, approved", [
    ("/approve", True), ("approve", True), (" APPROVE ", True), ("/deny", False), ("deny", False), ("Deny", False)])
def test_a_plain_answer_settles_the_only_request(gateway, text, approved):
    """Jamal, 2026-12-20: plain approve if only one is waiting."""
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    _until(lambda: gw.adapter.to(GROUP))
    assert ("Approved" if approved else "Refused") in gw.say(text, ALICE_DM, later=6)
    assert _done(thread, results)["approved"] is approved
    _nothing_leaked(gw.adapter, GROUP)


@pytest.mark.parametrize("text", ["/approve", "approve", "/deny", "deny"])
@pytest.mark.parametrize("how", [
    {"later": 0}, {"later": 4}, {"later": -60},                                            # in the same moment, or before it
    {"later": 60, "raw_message": {"timestamp": 1}}, {"later": 60, "timestamp": datetime(2026, 1, 1)},   # sent long ago, arrived now
])
def test_a_plain_answer_sent_before_the_request_could_be_read_settles_nothing(gateway, text, how):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    _until(lambda: gw.adapter.to(GROUP))
    told = gw.say(text, ALICE_DM, **how)
    assert "only just been sent" in told and code in told and not results
    gw.say(f"approve {code}", ALICE_DM)  # its code is always good, and needs no slash either
    assert _done(thread, results)["approved"] is True


class WhatsApp(TextAdapter):
    """The real adapter's send and its delivery reports; only the bridge behind it is made up."""
    def __init__(self, reply=None):
        from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
        super().__init__()
        real = self.real = object.__new__(WhatsAppAdapter)
        real.platform, real._running, real._http_session = Platform.WHATSAPP, True, object()
        real._reply_prefix = None
        self.reply, self.posted = reply or (lambda n: {"messageIds": [f"{n}a", f"{n}b"], "messageId": f"{n}b", "parts": 2}), 0

        async def post(_path, payload, *, timeout):
            self.posted += 1
            self.sent.append((payload["chatId"], payload["message"]))
            data = self.reply(self.posted)
            return SendResult(success=True, message_id=data.get("messageId"), raw_response=data)

        async def available():
            return None
        real._post_bridge_message, real._bridge_unavailable = post, available
        self.message_delivery = real.message_delivery

    async def send(self, chat_id, content, metadata=None, **_):
        return await self.real.send(chat_id, content, metadata=metadata)

    def report(self, message_id, chat, status="delivered", **more):
        self.real._log_delivery_status({"messageId": message_id, "chatId": chat, "status": status, **more})


PHONE, LID = "33600000001", "998877665544"
WA_DM = _source(f"{PHONE}@s.whatsapp.net", f"{PHONE}@s.whatsapp.net", "dm", Platform.WHATSAPP)
WA_GROUP = _source("1203@g.us", f"{PHONE}@s.whatsapp.net", "group", Platform.WHATSAPP)


@pytest.fixture
def mapped(monkeypatch, tmp_path):
    from gateway import whatsapp_identity
    monkeypatch.setattr(whatsapp_identity, "_lid_mapping_session_dir", lambda _home=None: tmp_path)
    (tmp_path / f"lid-mapping-{PHONE}.json").write_text(json.dumps(LID), encoding="utf-8")
    (tmp_path / f"lid-mapping-{LID}_reverse.json").write_text(json.dumps(PHONE), encoding="utf-8")


@pytest.mark.parametrize("text", ["/approve", "approve"])
@pytest.mark.parametrize("chat", [f"{PHONE}@s.whatsapp.net", f"{LID}@lid"])
def test_on_whatsapp_a_plain_answer_waits_for_the_delivery_of_every_part(gateway, mapped, text, chat):
    gw = gateway(REDIRECT, [WA_DM], adapter=WhatsApp(), platform=Platform.WHATSAPP)
    thread, results = gw.turn(WA_GROUP, _guard())
    _until(lambda: gw.adapter.to(WA_GROUP.chat_id))

    def refused():
        return "only just been sent" in gw.say(text, WA_DM, later=60) and not results
    assert refused()                                                     # accepted by the bridge, nothing more
    for wrong in ("1203@g.us", "44700000009@s.whatsapp.net", "111@lid", "", None):
        gw.adapter.report("1a", wrong)
    gw.adapter.report("1a", chat, "server_ack")
    gw.adapter.report("1a", chat, error="479")
    gw.adapter.report("1b", chat)
    assert refused()                                                     # the last part only
    gw.adapter.report("1a", chat)
    assert "only just been sent" in gw.say(text, WA_DM, later=4)         # all there, for four seconds
    gw.say(text, WA_DM, later=60)
    assert _done(thread, results)["approved"] is True


@pytest.mark.parametrize("reply", [{}, {"messageId": "1a"}, {"messageIds": ["1a"], "parts": 2}, {"messageIds": [], "parts": 0},
                                   {"messageIds": ["1a", None], "parts": 2}])
def test_a_send_whose_parts_are_not_all_known_takes_the_code_only(gateway, mapped, reply):
    gw = gateway(REDIRECT, [WA_DM], adapter=WhatsApp(lambda _n: reply), platform=Platform.WHATSAPP)
    thread, results = gw.turn(WA_GROUP, _guard())
    _until(lambda: gw.adapter.to(WA_GROUP.chat_id))
    gw.adapter.report("1a", WA_DM.chat_id)
    assert "Nothing was changed" in gw.say("approve", WA_DM, later=60) and not results
    gw.say(f"approve {_code(gw.adapter.to(WA_DM.chat_id)[0])}", WA_DM)
    assert _done(thread, results)["approved"] is True


def test_without_delivery_reports_only_telegram_goes_by_the_time_of_the_send(gateway, mapped):
    gw = gateway(REDIRECT, [WA_DM], platform=Platform.WHATSAPP)  # a WhatsApp adapter that cannot say
    thread, results = gw.turn(WA_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(WA_DM.chat_id))[0])
    _until(lambda: gw.adapter.to(WA_GROUP.chat_id))
    assert "Nothing was changed" in gw.say("approve", WA_DM, later=60) and not results
    gw.say(f"/deny {code}", WA_DM)
    _done(thread, results)


def test_old_delivery_reports_are_forgotten():
    adapter = WhatsApp()
    for n in range(600):
        adapter.report(f"B{n}", WA_DM.chat_id, "read")
    assert len(adapter.real._deliveries) == 512 and adapter.message_delivery("B599") and adapter.message_delivery("B0") == {}


@pytest.mark.parametrize("text", ["/approve", "approve", "/deny"])
@pytest.mark.parametrize("attached", [
    {"media_urls": ["/made/up.jpg"]}, {"message_type": "photo"}, {"message_type": "voice"},
    {"raw_message": {"hasMedia": True}}, {"raw_message": {"mediaType": "image"}}])           # it did not load, but it was there
def test_a_caption_is_not_an_answer(gateway, text, attached):
    from gateway.platforms.event import MessageType
    if "message_type" in attached:
        attached = {"message_type": MessageType(attached["message_type"])}
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    _until(lambda: gw.adapter.to(GROUP))
    told = gw.say(text, ALICE_DM, later=60, **attached)
    assert (told is None if text == "approve" else "Nothing was changed" in told) and not results
    gw.say(f"/deny {code}", ALICE_DM)
    _done(thread, results)


def test_no_request_slips_in_between_the_count_and_the_answer(gateway, monkeypatch):
    """The only request is counted and settled in one step: one that arrives meanwhile waits until that is done."""
    gw = gateway(REDIRECT, [ALICE_DM])
    one = gw.turn(IN_GROUP, _guard())
    _until(lambda: gw.adapter.to(GROUP))
    resolve, seen = gate.resolve_gateway_approval, []

    def slow(*args, **kwargs):
        seen.append(gw.turn(_source(GROUP_2, ALICE), _guard(COMMAND + " #2")))
        time.sleep(0.5)
        seen.append(f"k:{GROUP_2}" in gate._gateway_queues)
        return resolve(*args, **kwargs)
    monkeypatch.setattr(gate, "resolve_gateway_approval", slow)
    gw.say("/approve", ALICE_DM, later=60)
    monkeypatch.setattr(gate, "resolve_gateway_approval", resolve)
    assert _done(*one)["approved"] is True and seen[1] is False
    code = _code(_until(lambda: gw.adapter.to(ALICE)[1:])[0])
    assert not seen[0][1]  # the late one is still open, and needs its own answer
    gw.say(f"/deny {code}", ALICE_DM)
    assert _done(*seen[0])["approved"] is False


@pytest.mark.parametrize("text", ["yes", "ok", "👍", "approve it please", "I approve", "approved", "approve all", "approve 0G0G",
                                  "deny him", "approve.", "approve!", "deny.", "approve?", "`approve`"])
def test_a_conversation_is_never_an_answer(gateway, text):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    _until(lambda: gw.adapter.to(GROUP))
    assert gw.say(text, ALICE_DM, later=60) is None and not results
    assert gw.say("approve", ALICE_DM, later=60, media_urls=["/made/up.jpg"]) is None and not results
    gw.say("deny", ALICE_DM, later=60)
    _done(thread, results)
    assert gw.say("approve", ALICE_DM, later=60) is None  # nothing waits: it goes to the agent


@pytest.mark.parametrize("text", ["/approve", "approve", "/deny", "deny"])
def test_a_plain_answer_is_not_enough_for_two(gateway, text):
    """Two redirected ones, or one and the chat's own."""
    gw = gateway({**REDIRECT, "timeout": 30}, [ALICE_DM])
    one = gw.turn(IN_GROUP, _guard())
    first = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    two = gw.turn(_source(GROUP_2, ALICE), _guard(COMMAND + " #2"))
    second = _code(_until(lambda: gw.adapter.to(ALICE)[1:])[0])
    _until(lambda: gw.adapter.to(GROUP_2))
    told = gw.say(text, ALICE_DM, later=60)
    assert first in told and second in told and "Nothing was changed" in told and not one[1] and not two[1]
    gw.say(f"/approve {second}", ALICE_DM)
    assert _done(*two)["approved"] is True
    own = gw.turn(ALICE_DM, _guard(COMMAND + " #own"))
    _until(lambda: gw.adapter.to(ALICE)[2:])
    assert "Nothing was changed" in gw.say(text, ALICE_DM, later=60) and not one[1] and not own[1]
    gw.say("/deny all", ALICE_DM)
    assert _done(*own)["approved"] is False
    gw.say("/deny", ALICE_DM, later=60)  # one again
    assert _done(*one)["approved"] is False


def test_a_plain_approve_does_not_release_what_was_not_shown_whole(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    _until(lambda: gw.adapter.to(GROUP))
    gate.restrict_gateway_approval_text_to_deny(f"k:{GROUP}", gate._gateway_queues[f"k:{GROUP}"][0].data["request_id"])
    assert "can only be refused" in gw.say("approve", ALICE_DM, later=60) and not results
    gw.say("deny", ALICE_DM, later=60)
    assert _done(thread, results)["approved"] is False


def test_a_plain_word_needs_the_right_to_the_command(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    gw.runner._check_slash_access = lambda _source, *_commands: "not allowed"
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    assert gw.say("approve", ALICE_DM, later=60) is None and gw.say(f"approve {code}", ALICE_DM) is None and not results
    gw.say(f"/deny {code}", ALICE_DM)
    _done(thread, results)


@pytest.mark.parametrize("form", ["/approve all", "/approve always", "/approve session", "/deny all", "/deny not now"])
def test_no_other_form_settles_it(gateway, form):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    _until(lambda: gw.adapter.to(GROUP))
    assert "Nothing was changed" in (gw.say(form, ALICE_DM, later=60) or "Nothing was changed") and not results
    gw.say(f"/deny {code}", ALICE_DM)
    _done(thread, results)


@pytest.mark.parametrize("who, where", [
    (ALICE, IN_GROUP),                                # the requester, but in the group
    (BOB, _source(GROUP, BOB)),                       # another member, in the group
    (BOB, _source(BOB, BOB, "dm")),                   # another person's own private chat
    (BOB, _source(ALICE, BOB, "dm")),                 # right chat id, wrong person
    (ALICE, _source("7777", ALICE, "dm")),            # right person, another chat
])
@pytest.mark.parametrize("text", ["/approve", "/approve all", "/approve always", "/approve {code}", "/deny", "/deny all",
                                  "approve", "deny", "approve {code}"])
def test_nobody_else_and_nowhere_else(gateway, who, where, text):
    gw = gateway({**REDIRECT, "approvers": ["*"]}, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    _until(lambda: gw.adapter.to(GROUP))
    reply = gw.say(text.format(code=code), where, later=60)
    assert SECRET not in str(reply)
    assert len(gate._gateway_queues[f"k:{GROUP}"]) == 1 and not results
    gw.say(f"/approve {code}", ALICE_DM)
    assert _done(thread, results)["approved"] is True


def test_an_admin_is_not_the_requester(gateway):
    gw = gateway({**REDIRECT, "approvers": [BOB]}, [ALICE_DM])
    gw.runner.config.platforms[Platform.TELEGRAM].extra.update(allow_admin_from=[BOB], group_allow_admin_from=[BOB])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    request_id = gate._gateway_queues[f"k:{GROUP}"][0].data["request_id"]
    from gateway.approval_actor import approval_refusal
    for who, where in ((BOB, ALICE), (ALICE, GROUP), (ALICE, None), (ALICE, "7777")):  # a card moved or forged, too
        for choice in ("once", "deny"):
            assert gate.resolve_gateway_approval_card(f"k:{GROUP}", choice, request_id, actor_id=who, private_chat=where,
                                                      extra={"allow_admin_from": [BOB]}) == 0
        assert approval_refusal(f"k:{GROUP}", who, request_id=request_id, private_chat=where,
                                extra={"group_allow_admin_from": [BOB]})
    assert approval_refusal(f"k:{GROUP}", ALICE, request_id=request_id, private_chat=ALICE) is None
    gw.say(f"/deny {code}", ALICE_DM)
    _done(thread, results)


@pytest.mark.parametrize("call", [
    {}, {"resolve_all": True}, {"request_id": "ID"}, {"request_id": "ID", "private_actor": BOB},
    {"request_id": "ID", "private_actor": ""}, {"private_actor": ALICE}, {"resolve_all": True, "private_actor": ALICE},
])
@pytest.mark.parametrize("choice", ["once", "session", "always", "deny"])
def test_the_lowest_level_passes_over_it(gateway, call, choice):
    """Whatever surface calls (viewer, API, a future adapter): no person, wrong person or no request id settles it."""
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    _until(lambda: gw.adapter.to(ALICE))
    request_id = gate._gateway_queues[f"k:{GROUP}"][0].data["request_id"]
    call = {**call, **({"request_id": request_id} if "request_id" in call else {})}
    assert gate.resolve_gateway_approval(f"k:{GROUP}", choice, **call) == 0
    assert gate.resolve_gateway_approval(f"k:{GROUP}", "always", request_id=request_id, private_actor=ALICE) == 0
    assert gate.has_blocking_approval(f"k:{GROUP}") is False  # a "yes" in the group stays conversation
    assert gate.resolve_gateway_approval(f"k:{GROUP}", "deny", request_id=request_id, private_actor=ALICE) == 1
    _done(thread, results)


@pytest.mark.parametrize("mark", ["card", "text"])
def test_a_step_not_shown_whole_can_only_be_refused(gateway, mark):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    _until(lambda: gw.adapter.to(GROUP))
    request_id = gate._gateway_queues[f"k:{GROUP}"][0].data["request_id"]
    restrict = {"card": gate.restrict_gateway_approval_card_to_deny, "text": gate.restrict_gateway_approval_text_to_deny}[mark]
    restrict(f"k:{GROUP}", request_id)
    assert "can only be refused" in gw.say(f"/approve {code}", ALICE_DM) and not results
    assert gate.resolve_gateway_approval_card(f"k:{GROUP}", "once", request_id, actor_id=ALICE, private_chat=ALICE) == 0
    gw.say(f"/deny {code}", ALICE_DM)
    assert _done(thread, results)["approved"] is False


def test_two_waiting_requests_are_told_apart(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    one = gw.turn(IN_GROUP, _guard())
    first = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    two = gw.turn(_source(GROUP_2, ALICE), _guard(COMMAND + " #2"))
    second = _code(_until(lambda: gw.adapter.to(ALICE)[1:])[0])
    assert first != second
    for unclear in (f"/approve {first} {second}", f"/approve {first} always", f"/approve {first[:3]}"):
        assert "Nothing was changed" in gw.say(unclear, ALICE_DM)
    assert not one[1] and not two[1]
    gw.say(f"/approve {second}", ALICE_DM)
    assert _done(*two)["approved"] is True and not one[1]
    gw.say(f"/deny {first}", ALICE_DM)
    assert _done(*one)["approved"] is False


@pytest.mark.parametrize("verb", ["approve", "deny"])
def test_the_reply_names_the_codes_that_are_really_waiting(gateway, verb):
    """Jamal sent a bare /approve on 2026-12-20, was told "like /approve 4F2A", and typed exactly that."""
    bob_dm = _source(BOB, BOB, "dm")
    gw = gateway(REDIRECT, [ALICE_DM, bob_dm])
    nothing = gw.say(f"/{verb} 4F2A", ALICE_DM)
    assert "No request" in nothing and f"`/{verb}" not in nothing
    one = gw.turn(IN_GROUP, _guard())
    first = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    wrong = "0000" if first != "0000" else "1111"
    for unclear in (f"/{verb}", f"/{verb} {wrong}"):
        told = gw.say(unclear, ALICE_DM)
        assert "Nothing was changed" in told and re.findall(r"`/(\w+) (\w+)`", told) == [(verb, first)] and SECRET not in told
    assert first not in (gw.say(f"/{verb} {wrong}", bob_dm) or "")  # somebody else is told nothing
    two = gw.turn(_source(GROUP_2, ALICE), _guard(COMMAND + " #2"))
    second = _code(_until(lambda: gw.adapter.to(ALICE)[1:])[0])
    for unclear in (f"/{verb}", f"/{verb} {wrong}" if second != wrong else f"/{verb} XYZ1"):
        assert sorted(re.findall(r"`/(\w+) (\w+)`", gw.say(unclear, ALICE_DM))) == sorted([(verb, first), (verb, second)])
    assert not one[1] and not two[1]  # naming them released nothing
    for code, turn in ((first, one), (second, two)):
        gw.say(f"/{verb} {code}", ALICE_DM)
        assert _done(*turn)["approved"] is (verb == "approve")


ATTEMPTS = ["/approve 4F2A", "/approve 4F2A please", "/approve 4F2G", "/approve 4F2", "/approve `4f2a`", "/approve 4F2A.",
            "/approve it", "/approve ABCX", "/approve ABC", "/approve ABCDX", "/approve all ABCX", "/approve always 4F2A",
            "/approve always always", "/approve session all",
            "/deny 4F2A", "/deny 4F2A no thanks", "/deny 4F2G", "/deny ABCX", "/deny ABCDX no thanks", "/deny abc"]


@pytest.mark.parametrize("attempt", ATTEMPTS)
@pytest.mark.parametrize("both", [False, True])
def test_an_attempt_at_a_code_never_settles_the_chats_own_request(gateway, attempt, both):
    gw = gateway({**REDIRECT, "timeout": 30}, [ALICE_DM])
    own = gw.turn(ALICE_DM, _guard(COMMAND + " #own"))
    _until(lambda: gw.adapter.to(ALICE))
    away = gw.turn(IN_GROUP, _guard()) if both else None
    if both:
        code = _code(_until(lambda: gw.adapter.to(ALICE)[1:])[0])
        if code in attempt.upper():
            pytest.skip("the made-up code happened to be the real one")
    assert "Nothing was changed" in gw.say(attempt, ALICE_DM)
    assert not own[1] and (not both or not away[1])
    if both:
        assert "Nothing was changed" in gw.say("/approve", ALICE_DM)  # it could mean either
        gw.say(f"/approve {code}", ALICE_DM)
        assert _done(*away)["approved"] is True and not own[1]
    gw.say("/approve", ALICE_DM)
    assert _done(*own)["approved"] is True


def test_the_chats_own_answers_never_touch_a_redirected_request(gateway):
    gw = gateway({**REDIRECT, "timeout": 30}, [ALICE_DM])
    away = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    own = gw.turn(ALICE_DM, _guard(COMMAND + " #own"))
    _until(lambda: gw.adapter.to(ALICE)[1:])
    gw.say("/approve all", ALICE_DM)
    assert _done(*own)["approved"] is True and not away[1]
    own = gw.turn(ALICE_DM, _guard(COMMAND + " #own2"))
    _until(lambda: gw.adapter.to(ALICE)[2:])
    gw.say("/deny because I said so", ALICE_DM)
    assert _done(*own)["approved"] is False and not away[1]
    gw.say(f"/approve {code}", ALICE_DM)
    assert _done(*away)["approved"] is True


@pytest.mark.parametrize("approvals", [{}, {"shared_chat_mode": "deny"}, {"shared_chat_mode": "ask"}])
def test_without_redirects_open_prompts_take_answers_as_ever(gateway, approvals):
    from approval import slash_confirm
    gw = gateway(approvals, [ALICE_DM])
    ran = []

    async def confirmed(choice):
        ran.append(choice)
        return "done"
    slash_confirm.register(f"k:{ALICE}", "c1", "/reload mcp", confirmed)
    gw.say("/approve 1234", ALICE_DM)
    assert ran == ["once"]


@pytest.mark.parametrize("approvals", [{}, {"shared_chat_mode": "deny"}, {"shared_chat_mode": "ask"}])
@pytest.mark.parametrize("text, approved", [("/approve 1234", True), ("/deny dead", False), ("/deny 2024", False)])
def test_without_redirects_answers_are_read_as_ever(gateway, approvals, text, approved):
    gw = gateway({**approvals, "timeout": 30}, [ALICE_DM])
    own = gw.turn(ALICE_DM, _guard())
    _until(lambda: gw.adapter.to(ALICE))
    gw.say(text, ALICE_DM)
    assert _done(*own)["approved"] is approved


@pytest.mark.parametrize("answer", ["/approve {code}", "/approve ABCX", "/approve ABC", "/approve ABCDX", "/approve please do",
                                    "/approve all", "/approve session", "/approve always", "/approve all always",
                                    "/approve always always", "/deny all", "/deny {code}", "/deny ABCX", "/deny not that one"])
def test_open_confirmation_and_update_prompts_take_only_a_plain_answer(gateway, answer):
    from approval import slash_confirm
    gw = gateway(REDIRECT, [ALICE_DM])
    ran = []

    async def confirmed(choice):
        ran.append(choice)
        return "done"
    state = SimpleNamespace(persistent=SimpleNamespace(update_prompt_pending=True, approvals=None))
    gw.runner._peek_session_state = lambda key: state if key == f"k:{ALICE}" else None
    gw.runner._hm_write_update_response = lambda text: ran.append(text)
    thread, results = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    for update_open in (True, False):  # each prompt on its own: the update prompt is asked first
        state.persistent.update_prompt_pending = update_open
        slash_confirm.register(f"k:{ALICE}", "c1", "/reload mcp", confirmed)
        if "{code}" not in answer or update_open:
            gw.say(answer.format(code=code), ALICE_DM)
        assert ran == [] and slash_confirm.get_pending(f"k:{ALICE}")
    gw.say("/approve", ALICE_DM)  # a plain yes still belongs to the open confirmation
    assert ran == ["once"]
    slash_confirm.clear(f"k:{ALICE}")
    gw.say(f"/deny {code}", ALICE_DM)
    _done(thread, results)


def test_another_chat_goes_on_while_a_group_waits(gateway):
    gw = gateway(REDIRECT, [ALICE_DM, _source(BOB, BOB, "dm")])
    waiting = gw.turn(IN_GROUP, _guard())
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    other = gw.turn(_source(BOB, BOB, "dm"), lambda: gate.check_all_command_guards("echo hello", "local"))
    assert _done(*other)["approved"] is True and not waiting[1]
    gw.say(f"/approve {code}", ALICE_DM)
    _done(*waiting)


def test_identical_parallel_steps_ask_once_at_a_time_and_never_leak(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _side_by_side(_guard(), _guard()))
    code = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    time.sleep(0.3)
    assert len(gw.adapter.to(ALICE)) == 1
    gw.say(f"/deny {code}", ALICE_DM)
    for result in _done(thread, results, 12):
        assert result["approved"] is False and SECRET not in repr(result)
    _nothing_leaked(gw.adapter, GROUP)


@pytest.mark.parametrize("still_admitted", [True, False])
def test_each_further_prompt_takes_the_route_that_holds_then(gateway, still_admitted):
    """Two identical steps wait, the first gets its OK for one run; the second asks anew, if it still may."""
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _side_by_side(_guard(), _guard()))
    first = _code(_until(lambda: gw.adapter.to(ALICE))[0])
    time.sleep(0.2)
    gw.admitted = lambda _source: still_admitted
    gw.say(f"/approve {first}", ALICE_DM)
    if still_admitted:
        second = _code(_until(lambda: gw.adapter.to(ALICE)[1:])[0])
        assert second != first
        gw.say(f"/deny {second}", ALICE_DM)
    outcomes = _done(thread, results, 12)
    assert sorted(o["approved"] for o in outcomes) == [False, True]
    if not still_admitted:
        assert len(gw.adapter.to(ALICE)) == 1 and not gate._gateway_queues
    _nothing_leaked(gw.adapter, GROUP)


@pytest.mark.parametrize("gone", ["cleared", "answered"])
def test_a_request_that_is_gone_before_it_is_sent_reaches_nobody(gateway, monkeypatch, gone):
    """The hooks of a slow plugin run between queueing and sending: whatever happens there, the group gets nothing."""
    gw = gateway(REDIRECT, [ALICE_DM])
    key = f"k:{GROUP}"

    def hook(name, **_):
        if name == "pre_approval_request" and (queue := gate._gateway_queues.get(key)):
            if gone == "cleared":
                gate.clear_session(key)
            else:
                assert "Nothing was changed" in gw.say("/approve", ALICE_DM)
                gate.resolve_gateway_approval(key, "deny", request_id=queue[0].data["request_id"], private_actor=ALICE)
    monkeypatch.setattr(approval_context, "_fire_approval_hook", hook)
    result = _done(*gw.turn(IN_GROUP, _guard()))
    assert result["approved"] is False and SECRET not in repr(result) and gw.adapter.sent == []


def test_a_configured_transport_never_sees_it(gateway, monkeypatch):
    gw = gateway(REDIRECT, [ALICE_DM])
    monkeypatch.setattr(gate, "_present_with_selected_transport", lambda **_: pytest.fail("the transport was asked"))
    thread, results = gw.turn(IN_GROUP, _guard())
    gw.say(f"/deny {_code(_until(lambda: gw.adapter.to(ALICE))[0])}", ALICE_DM)
    _done(thread, results)


@pytest.mark.parametrize("work", ["command", "write"])
def test_without_a_notifier_the_wording_is_the_fixed_one(gateway, work):
    gw = gateway(REDIRECT, [ALICE_DM])

    def ask():
        gate.unregister_gateway_notify(f"k:{GROUP}")
        return _guard()()["message"] if work == "command" else _ask_protected_write()
    assert _done(*gw.turn(IN_GROUP, ask)) == approval_context.SHARED_CHAT_BLOCK and gw.adapter.sent == []


def test_attached_viewers_are_not_shown_it(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    shown = []
    authority = SimpleNamespace(check_approval_generation=lambda *_: None,
                                register_approval=lambda *a, **k: shown.append(a))
    thread, results = gw.turn(IN_GROUP, _guard(), owner=(authority, "s", 1))
    _until(lambda: gw.adapter.to(ALICE))
    assert gate._gateway_queues[f"k:{GROUP}"] and gate.list_gateway_approvals(f"k:{GROUP}") == []
    assert gate.get_pending_gateway_approval(f"k:{GROUP}") is None
    gw.say(f"/deny {_code(_until(lambda: gw.adapter.to(ALICE))[0])}", ALICE_DM)
    _done(thread, results)
    assert shown == []


def test_a_background_childs_request_leaves_the_groups_typing_alone(gateway, monkeypatch):
    gw = gateway(REDIRECT, [ALICE_DM])
    real = TurnRunner._render_approval_sync
    monkeypatch.setattr(TurnRunner, "_approval_notify_sync", lambda self, data: real(self, data, background=True))
    thread, results = gw.turn(IN_GROUP, _guard())
    gw.say(f"/deny {_code(_until(lambda: gw.adapter.to(ALICE))[0])}", ALICE_DM)
    _done(thread, results)
    assert gw.adapter.typing == []


def test_typing_comes_back_when_the_answer_beats_the_receipt(gateway):
    class Slow(TextAdapter):
        async def send(self, chat_id, content, metadata=None, **_):
            result = await super().send(chat_id, content, metadata)
            if chat_id == ALICE:
                await asyncio.sleep(0.5)
            return result
    gw = gateway(REDIRECT, [ALICE_DM], adapter=Slow())
    thread, results = gw.turn(IN_GROUP, _guard())
    gw.say(f"/deny {_code(_until(lambda: gw.adapter.to(ALICE))[0])}", ALICE_DM)
    _done(thread, results)
    _until(lambda: gw.adapter.typing and gw.adapter.typing[-1] == ("resume", GROUP))


def test_an_ok_comes_with_the_order_to_keep_it_private(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    gw.say(f"/approve {_code(_until(lambda: gw.adapter.to(ALICE))[0])}", ALICE_DM)
    result = _done(thread, results)
    assert result["approved"] is True and result["description"] == shared_chat.APPROVED_NOTE


# ── Blocked as before ───────────────────────────────────────────────────────────────────────

def _blocked(gw, source=IN_GROUP, actor=None):
    result = _done(*gw.turn(source, _guard(), actor=actor))
    assert result["approved"] is False and result["message"] == approval_context.SHARED_CHAT_BLOCK
    assert SECRET not in repr(result) and not gate._gateway_queues
    return gw.adapter.sent


@pytest.mark.parametrize("sources", [
    [],                                                      # never wrote privately
    [_source(BOB, BOB, "dm")],                               # only someone else did
    [_source(GROUP_2, ALICE)],                               # only another group
    [_source("7777", ALICE, "dm")],                          # a "dm" whose id is not hers
    [_source(ALICE, BOB, "dm")],                             # her chat id, another sender
    [_source(ALICE, ALICE, "dm", shared_session=True)],      # a chat several people share
    [_source(ALICE, ALICE, "dm", platform=Platform.SIGNAL)],  # another platform
])
def test_without_a_proven_private_chat_the_step_is_blocked(gateway, sources):
    assert _blocked(gateway(REDIRECT, sources)) == []


def test_no_longer_admitted(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])
    gw.admitted = lambda _source: False
    assert _blocked(gw) == []


def test_text_of_several_people_has_no_requester(gateway):
    assert _blocked(gateway(REDIRECT, [ALICE_DM]), actor="") == []


@pytest.mark.parametrize("approvals", [
    {"shared_chat_mode": "deny"},
    {"shared_chat_mode": "deny", "shared_chat_redirect": ""},
    {"shared_chat_mode": "deny", "shared_chat_redirect": True},
    {"shared_chat_mode": "deny", "shared_chat_redirect": ["private"]},
    {"shared_chat_mode": "deny", "shared_chat_redirect": "Private chat"},
    {"shared_chat_mode": "deny", "shared_chat_trusted": {"telegram": [GROUP]}},
    {"shared_chat_mode": "deny", "shared_chat_trusted": ["telegram"]},
])
def test_off_or_malformed_settings_block(gateway, approvals):
    assert _blocked(gateway(approvals, [ALICE_DM])) == []


def test_an_error_while_choosing_the_route_blocks(gateway):
    gw = gateway(REDIRECT, [ALICE_DM])

    def broken():
        raise RuntimeError(SECRET)
    gw.runner.session_store.list_sessions = broken
    assert _blocked(gw) == []


def test_a_private_message_that_fails_blocks_without_a_promise_in_the_group(gateway):
    gw = gateway(REDIRECT, [ALICE_DM], adapter=TextAdapter(fail_for=[ALICE]))
    assert _blocked(gw) == []
    _until(lambda: ("resume", GROUP) in gw.adapter.typing)


def test_the_private_chat_vanishing_between_gate_and_send_blocks(gateway, monkeypatch):
    gw = gateway(REDIRECT, [ALICE_DM])
    real, calls = shared_chat.route, []

    def once():
        calls.append(1)
        return real() if len(calls) == 1 else shared_chat.Route("block")
    monkeypatch.setattr(shared_chat, "route", once)
    assert _blocked(gw) == []


def test_the_default_mode_is_untouched_by_the_new_settings(gateway):
    gw = gateway({"shared_chat_mode": "ask", "shared_chat_redirect": "private"}, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, _guard())
    assert COMMAND in _until(lambda: gw.adapter.to(GROUP))[0]
    assert gw.adapter.to(ALICE) == []
    gw.say("/approve", IN_GROUP)
    assert _done(thread, results)["approved"] is True


@pytest.mark.parametrize("value, seconds", [(600, 600), (5, 30), (99999, 3600), ("600", 600), (True, 600), (None, 600)])
def test_the_private_window_has_sane_bounds(gateway, value, seconds):
    gateway({**REDIRECT, "shared_chat_private_timeout": value})
    assert shared_chat.private_timeout_s() == seconds


# ── The other places that ask a person ──────────────────────────────────────────────────────

def _ask_protected_write():
    from tools.builtin.files import guards
    return guards._request_protected_instruction_approval([f"/made/up/{SECRET}/SOUL.md"])


def _ask_mcp_consent():
    from approval.prompt import request_elicitation_consent
    return request_elicitation_consent(f"Send {SECRET}?", "mcp server asks", remember_key="mcp:some")


@pytest.mark.parametrize("work, yes, no", [
    (_ask_protected_write, None, shared_chat.NOT_APPROVED),
    (_ask_mcp_consent, "accept", "decline"),
    (lambda: gate.check_execute_code_guard(f"import os\nos.system('echo {SECRET}')", "local")["approved"], True, False),
    (lambda: gate.request_tool_approval("t", f"writes {SECRET}", rule_key="t:w")["approved"], True, False),
])
@pytest.mark.parametrize("approve", [True, False])
def test_every_gate_takes_the_private_lane(gateway, work, yes, no, approve):
    gw = gateway(REDIRECT, [ALICE_DM])
    thread, results = gw.turn(IN_GROUP, work)
    prompt = _until(lambda: gw.adapter.to(ALICE))[0]
    assert SECRET in prompt and "/approve always" not in prompt and "/approve session" not in prompt
    gw.say(f"/{'approve' if approve else 'deny'} {_code(prompt)}", ALICE_DM)
    assert _done(thread, results) == (yes if approve else no)
    _nothing_leaked(gw.adapter, GROUP)


def test_an_mcp_servers_form_is_still_declined(gateway, monkeypatch):
    """The form asker posts into the turn's own chat; it has no private lane."""
    from tools.mcp import elicitation
    gw = gateway(REDIRECT, [ALICE_DM])
    monkeypatch.setattr(elicitation, "ask_form", lambda *a, **k: pytest.fail("a form was shown"))
    handler = object.__new__(next(cls for cls in vars(elicitation).values()
                                  if isinstance(cls, type) and "_ask" in vars(cls)))
    handler.server_name, handler.timeout = "srv", 5
    assert _done(*gw.turn(IN_GROUP, lambda: handler._ask(SECRET, {}).action)) == "decline"
    assert gw.adapter.sent == []


# ── WhatsApp: the same person under a phone number and a LID ────────────────────────────────

def test_whatsapp_joins_phone_and_lid_only_through_the_bridges_mapping(gateway, monkeypatch, tmp_path):
    import json
    from gateway import whatsapp_identity
    monkeypatch.setattr(whatsapp_identity, "_lid_mapping_session_dir", lambda _home=None: tmp_path)
    phone, lid = "33600000001", "998877665544"
    dm = _source(f"{phone}@s.whatsapp.net", f"{phone}@s.whatsapp.net", "dm", Platform.WHATSAPP)
    group = _source("1203@g.us", f"{lid}@lid", "group", Platform.WHATSAPP)
    gw = gateway(REDIRECT, [dm], platform=Platform.WHATSAPP)
    assert _blocked(gw, group) == []  # no mapping: not proven to be the same person
    (tmp_path / f"lid-mapping-{phone}.json").write_text(json.dumps(lid), encoding="utf-8")
    (tmp_path / f"lid-mapping-{lid}_reverse.json").write_text(json.dumps(phone), encoding="utf-8")
    thread, results = gw.turn(group, _guard())
    prompt = _until(lambda: gw.adapter.to(dm.chat_id))[0]
    gw.say(f"/approve {_code(prompt)}", dm)
    assert _done(thread, results)["approved"] is True
    _nothing_leaked(gw.adapter, group.chat_id)


# ── Telegram: the real button card, tapped ──────────────────────────────────────────────────

@pytest.mark.parametrize("tapper, chat, kind, choice, approved", [
    (ALICE, ALICE, "private", "once", True), (ALICE, ALICE, "private", "deny", False), (BOB, ALICE, "private", "once", None),
    (ALICE, GROUP, "supergroup", "once", None), (ALICE, ALICE, "supergroup", "once", None), (ALICE, "7777", "private", "deny", None),
    (ALICE, None, None, "once", None),
])
def test_the_telegram_card_in_the_private_chat(gateway, monkeypatch, tapper, chat, kind, choice, approved):
    from unittest.mock import AsyncMock, MagicMock
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    from tests.gateway.test_telegram_approval_buttons import _make_adapter
    card = _make_adapter()
    posted = []

    async def send_message(**kwargs):
        posted.append(kwargs)
        return MagicMock(message_id=len(posted))
    card._bot = MagicMock(send_message=send_message, send_chat_action=AsyncMock(), edit_message_text=AsyncMock())
    gw = gateway(REDIRECT, [ALICE_DM], adapter=card)
    thread, results = gw.turn(IN_GROUP, _guard())
    _until(lambda: len(posted) >= 2 and card._approval_state)
    assert str(posted[0]["chat_id"]) == ALICE and SECRET in posted[0]["text"] and "10 minutes" in posted[0]["text"]
    assert all(SECRET not in p["text"] for p in posted if str(p["chat_id"]) == GROUP)
    (card_id,) = card._approval_state

    def tap(who, where, chat_type, what):
        query = AsyncMock()
        query.data, query.from_user = f"ea:{what}:{card_id}", MagicMock(id=int(who), first_name="x")
        query.message = MagicMock(chat_id=where, message_thread_id=None, text="card")
        asyncio.run_coroutine_threadsafe(card._handle_exec_approval_callback(
            query, query.data, {"chat_id": where, "chat_type": chat_type, "thread_id": None, "user_name": "x"}),
            gw.loop).result(10)
        return query
    query = tap(tapper, chat, kind, choice)
    if approved is None:
        assert not results and gate._gateway_queues
        query.answer.assert_awaited()  # told so, and the card still works for the requester
        assert card_id in card._approval_state
        tap(ALICE, ALICE, "private", "once")
        assert _done(thread, results)["approved"] is True
        return
    assert _done(thread, results)["approved"] is approved


# ── Slack: the channel itself ───────────────────────────────────────────────────────────────

TEAM, CHANNEL = "T1HOUSE", "C1OPS"
TRUSTED = {"shared_chat_mode": "deny", "shared_chat_trusted": {"slack": [TEAM]}}
IN_CHANNEL = _source(CHANNEL, "U1ALICE", "group", Platform.SLACK)
UNSHARED = {"id": CHANNEL, "is_private": True, "is_shared": False, "is_ext_shared": False, "is_org_shared": False,
            "is_pending_ext_shared": False, "pending_shared": [], "shared_team_ids": [TEAM], "context_team_id": TEAM}


class SlackChannel(TextAdapter):
    def __init__(self, answer):
        super().__init__()
        self.answer, self.checks = answer, 0

    async def unshared_channel_team(self, channel_id):
        self.checks += 1
        assert channel_id == CHANNEL
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_in_a_trusted_channel_the_request_appears_there(gateway):
    gw = gateway({**TRUSTED, "timeout": 30}, adapter=SlackChannel(TEAM), platform=Platform.SLACK)
    thread, results = gw.turn(IN_CHANNEL, _guard())
    assert COMMAND in _until(lambda: gw.adapter.to(CHANNEL))[0]
    refused = gw.say("/approve", _source(CHANNEL, "U2BOB", "group", Platform.SLACK))
    assert "user-U1ALICE" in refused and not results  # default approvers, and still not just anyone
    gw.say("/approve", IN_CHANNEL)
    assert _done(thread, results)["approved"] is True and gw.adapter.checks >= 1


@pytest.mark.parametrize("approvals, answer", [
    (TRUSTED, ""), (TRUSTED, "T2OTHER"), (TRUSTED, None), (TRUSTED, RuntimeError("slack is down")),
    ({**TRUSTED, "shared_chat_trusted": {"slack": TEAM}}, TEAM),
    ({**TRUSTED, "shared_chat_trusted": {"slack": []}}, TEAM),
    ({**TRUSTED, "shared_chat_trusted": {"slack": [TEAM, 5]}}, TEAM),
    ({**TRUSTED, "shared_chat_trusted": "slack"}, TEAM),
    (REDIRECT, TEAM),
])
def test_a_channel_that_is_not_proven_unshared_blocks(gateway, approvals, answer):
    gw = gateway(approvals, [_source("D1", "U1ALICE", "dm", Platform.SLACK)], adapter=SlackChannel(answer),
                 platform=Platform.SLACK)
    assert _blocked(gw, IN_CHANNEL) == []


def test_slack_that_does_not_answer_blocks(gateway, monkeypatch):
    monkeypatch.setattr(shared_chat, "_SLACK_CHECK_TIMEOUT_S", 0.2)
    adapter = SlackChannel(TEAM)

    async def hang(_channel):
        await asyncio.sleep(30)
    adapter.unshared_channel_team = hang
    assert _blocked(gateway(TRUSTED, adapter=adapter, platform=Platform.SLACK), IN_CHANNEL) == []


@pytest.mark.parametrize("change, team", [
    ({}, TEAM),
    *(({flag: True}, "") for flag in ("is_shared", "is_ext_shared", "is_org_shared", "is_pending_ext_shared")),
    *(({flag: None}, "") for flag in ("is_shared", "is_ext_shared", "is_org_shared", "is_pending_ext_shared")),
    ({"pending_shared": ["T9"]}, ""), ({"pending_connected_team_ids": ["T9"]}, ""),
    ({"shared_team_ids": [TEAM, "T9"]}, ""), ({"connected_team_ids": ["T9"]}, ""), ({"context_team_id": "T9"}, ""),
    ({"id": "C9"}, ""), ("not ok", ""), ("raises", "raises"),
])
def test_what_slack_must_say_about_the_channel(change, team):
    from unittest.mock import AsyncMock, MagicMock
    from plugins.platforms.slack.adapter import SlackAdapter
    client = MagicMock()
    payload = {"ok": change != "not ok", "channel": {**UNSHARED, **(change if isinstance(change, dict) else {})}}
    client.conversations_info = AsyncMock(return_value=payload,
                                          side_effect=RuntimeError("down") if change == "raises" else None)
    adapter = object.__new__(SlackAdapter)
    adapter._app, adapter._channel_team = object(), {CHANNEL: TEAM}
    adapter._get_client = lambda _channel, team_id=None: client
    if team == "raises":
        with pytest.raises(RuntimeError):
            asyncio.run(adapter.unshared_channel_team(CHANNEL))
        return
    assert asyncio.run(adapter.unshared_channel_team(CHANNEL)) == team
    adapter._channel_team = {}
    assert asyncio.run(adapter.unshared_channel_team(CHANNEL)) == ""
