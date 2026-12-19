"""Session-scoped context variables for the Hermes gateway.

Replaces the old ``os.environ``-based ``HERMES_SESSION_*`` state with task-local ``ContextVar``s
(inherited by ``run_in_executor`` threads), so concurrently handled messages no longer clobber each
other's routing ids.  ``get_session_env`` is a drop-in for ``os.getenv``.
"""

import os
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

# "Never set here" (falls back to os.environ for CLI/cron) vs "" = explicitly cleared (no fallback).
_UNSET: Any = object()

# Once engaged, the subprocess env bridge treats ContextVars as authoritative and an
# _UNSET var as "no session in THIS task".
_session_context_engaged: bool = False


def engage_session_context() -> None:
    """Mark this process as a session host before a turn can write the shared env mirror."""
    global _session_context_engaged
    _session_context_engaged = True


def session_context_engaged() -> bool:
    """Whether unbound readers must ignore the process-wide session mirror."""
    return _session_context_engaged


# --- Per-task session variables: bound by set_session_vars / cleared to "" by clear_session_vars;
# tuple ORDER is the positional order of ``values`` in set_session_vars (zipped).
# * SCOPE_ID: platform-neutral scope (guild / workspace / Matrix server) so async producers can
#   persist a completion's full routing origin (relay egress guards need it).
# * UI_SESSION_ID: in-process UI tab id, separate from the durable SESSION_ID, so a stale/rotated
#   durable key is not consumed by the wrong poller.
# * MESSAGE_ID: reply anchor keeping notifications inside the originating Telegram topic.
# * CRON_SESSION: tri-state — _UNSET = legacy env fallback; "1" = cron; "" = non-cron, masks env.
_SESSION_VARS = (
    _SESSION_PLATFORM, _SESSION_SOURCE, _SESSION_CHAT_ID, _SESSION_CHAT_TYPE,
    _SESSION_CHAT_NAME, _SESSION_THREAD_ID, _SESSION_USER_ID, _SESSION_USER_ID_ALT,
    _SESSION_USER_NAME, _SESSION_SCOPE_ID, _SESSION_KEY, _SESSION_ID,
    _SESSION_UI_SESSION_ID, _SESSION_MESSAGE_ID, _SESSION_PROFILE, _CRON_SESSION, _SESSION_PARENT_CHAT_ID,
    _SESSION_ACTOR_ID, _SESSION_ACTOR_NAME,
) = tuple(ContextVar(name, default=_UNSET) for name in (
    "HERMES_SESSION_PLATFORM", "HERMES_SESSION_SOURCE", "HERMES_SESSION_CHAT_ID",
    "HERMES_SESSION_CHAT_TYPE", "HERMES_SESSION_CHAT_NAME", "HERMES_SESSION_THREAD_ID",
    "HERMES_SESSION_USER_ID", "HERMES_SESSION_USER_ID_ALT", "HERMES_SESSION_USER_NAME",
    "HERMES_SESSION_SCOPE_ID", "HERMES_SESSION_KEY", "HERMES_SESSION_ID",
    "HERMES_UI_SESSION_ID", "HERMES_SESSION_MESSAGE_ID", "HERMES_SESSION_PROFILE",
    "HERMES_CRON_SESSION", "HERMES_SESSION_PARENT_CHAT_ID",
    # The trusted sender of THIS turn. USER_ID is the session ROUTE (kanban/cron/send_message rebuild
    # routes from it) and is empty in a shared chat (Telegram observe mode); ACTOR is who asked.
    "HERMES_SESSION_ACTOR_ID", "HERMES_SESSION_ACTOR_NAME",
))

# The MessageEvent of the running gateway turn. Another sender's input folded into the running turn
# (steer, redirect) clears its user in place (``absorb_turn_input``); the worker's copied ACTOR vars
# cannot change from outside, so ``get_session_env`` re-reads the actor through it.
_SESSION_TURN_EVENT: ContextVar[Any] = ContextVar("HERMES_SESSION_TURN_EVENT", default=None)
_ACTOR_VAR_NAMES = frozenset({"HERMES_SESSION_ACTOR_ID", "HERMES_SESSION_ACTOR_NAME"})

# Whether this channel can route an ASYNC completion back AFTER the turn ends (see
# ``async_delivery_supported()``).  _UNSET => supported (CLI, contextvar-unaware paths); stateless
# adapters (API server, Kanban workers) opt OUT via ``supports_async_delivery = False`` at bind.
_SESSION_ASYNC_DELIVERY = ContextVar("HERMES_SESSION_ASYNC_DELIVERY", default=_UNSET)

# Request-local proof that the client resumes SessionDB history. No env fallback
# or child-process export: a bound id alone cannot authorize detached delivery.
_SESSION_HISTORY_DELIVERY = ContextVar("HERMES_SESSION_HISTORY_DELIVERY", default=_UNSET)

# The current turn's trusted sender for tool hooks. The role is the adapter-verified
# ``SessionSource.sender_role`` ("owner"/"member" in a trusted group, else ""), never message text;
# ``pre_tool_call``/``post_tool_call`` carry it so a plugin can restrict one turn of a shared group
# session. The ContextVar holds a mutable holder shared with the turn's worker threads (copied
# contexts keep the same object), so a sender folded into the running turn (steer, redirect) can
# downgrade it mid-run. Not in _VAR_MAP: no env fallback, no export to child processes.
class _TurnSender:
    __slots__ = ("__weakref__", "role", "sender_id")

    def __init__(self, role: str, sender_id: str):
        self.role, self.sender_id = role, sender_id


_TURN_SENDER: ContextVar[Any] = ContextVar("HERMES_TURN_SENDER", default=_UNSET)
# The bound turn's chat is one session every participant shares, even where its chat type is "dm" (a group DM).
_TURN_CHAT_SHARED: ContextVar[bool] = ContextVar("HERMES_TURN_CHAT_SHARED", default=False)
_SENDER_ROLES = frozenset({"owner", "member"})

# Fork (launch adapter): the trusted label of the turn's ORIGIN for opted-in MCP servers
# (``tools.mcp_tool_handlers._session_meta``). The gateway binds it from its own routing, never from
# message text: a local session's frozen ``origin`` label, ``platform:<name>`` for a turn an adapter
# delivered (Slack, WhatsApp, ...), ``cron`` for a scheduler run. "" when the context is genuinely
# missing (a local session without an origin, a failed policy lookup), so a door that requires a
# source refuses. Not in _VAR_MAP: no env fallback, no export to child processes.
_TURN_ORIGIN: ContextVar[Any] = ContextVar("HERMES_TURN_ORIGIN", default=_UNSET)
# session_key -> the live turn-sender holders bound for it (busy-path folds downgrade them all).
_TURN_SENDERS_BY_SESSION: dict[str, "weakref.WeakSet[_TurnSender]"] = {}

# Cron auto-delivery vars, set per-job in run_job() so concurrent jobs don't clobber.
_CRON_AUTO_DELIVER_PLATFORM = ContextVar("HERMES_CRON_AUTO_DELIVER_PLATFORM", default=_UNSET)
_CRON_AUTO_DELIVER_CHAT_ID = ContextVar("HERMES_CRON_AUTO_DELIVER_CHAT_ID", default=_UNSET)
_CRON_AUTO_DELIVER_THREAD_ID = ContextVar("HERMES_CRON_AUTO_DELIVER_THREAD_ID", default=_UNSET)

# Legacy env-var name -> ContextVar for get_session_env (_SESSION_ASYNC_DELIVERY deliberately
# absent: it is a bool capability, read via async_delivery_supported).
_VAR_MAP = {var.name: var for var in (
    *_SESSION_VARS, _CRON_AUTO_DELIVER_PLATFORM, _CRON_AUTO_DELIVER_CHAT_ID,
    _CRON_AUTO_DELIVER_THREAD_ID,
)}


def _runtime_cwd(func: str, *args: Any) -> None:
    """Best-effort call of ``agent.runtime_cwd.<func>``; import/runtime failures are ignored."""
    try:
        from agent import runtime_cwd
        getattr(runtime_cwd, func)(*args)
    except Exception:
        pass


def set_current_session_id(session_id: str) -> None:
    """Synchronize ``HERMES_SESSION_ID`` across ContextVar and ``os.environ`` (tools read it
    with an os.environ fallback).  Delegated subagent children (built in the parent process)
    get ONLY the task-local write, or they would clobber the parent's id."""
    _SESSION_ID.set(session_id)
    try:
        from agent.delegation_context import is_delegated_child_context
        if is_delegated_child_context():
            return
    except Exception:
        pass
    os.environ["HERMES_SESSION_ID"] = session_id


@contextmanager
def mask_session_context() -> Iterator[None]:
    """Hide the asking turn and stale env fallback during delivery, keeping the profile."""
    engage_session_context()
    tokens = [var.set("") for var in _VAR_MAP.values() if var is not _SESSION_PROFILE]
    try:
        yield
    finally:
        for token in reversed(tokens):
            token.var.reset(token)


@contextmanager
def scoped_current_session_id(session_id: str | None = None) -> Iterator[None]:
    """Bind a task-local session id and restore the prior value on exit; never touches
    ``os.environ``.  ``session_id=None`` is a pure save/restore boundary."""
    previous = _SESSION_ID.get()
    if session_id is not None:
        _SESSION_ID.set(session_id)
    try:
        yield
    finally:
        _SESSION_ID.set(previous)


@contextmanager
def scoped_turn_actor(event: Any, turn: Any) -> Iterator[None]:
    """Bind *event*'s sender as the actor of a turn run inside an already bound one (a queued follow-up
    drained as the next turn), restoring the outer turn's actor on exit. The sender rides on the event,
    else its source (``MessageEvent.sender_id``). *turn* (the session slot's ``TurnState``) runs *event*
    meanwhile, so a steer or redirect folds into (and clears the actor of) the event read here."""
    actor = event if getattr(event, "user_id", None) is not None else getattr(event, "source", None)
    tokens = ((_SESSION_ACTOR_ID, _SESSION_ACTOR_ID.set(str(getattr(actor, "user_id", None) or ""))),
              (_SESSION_ACTOR_NAME, _SESSION_ACTOR_NAME.set(str(getattr(actor, "user_name", None) or ""))),
              (_SESSION_TURN_EVENT, _SESSION_TURN_EVENT.set(event)))
    try:
        with turn.running_follow_up(event):
            yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


@contextmanager
def scoped_session_key(session_key: str) -> Iterator[None]:
    """Bind only the route key of the session a call works for (a hook fired for it outside its
    turn) and restore the prior value on exit; never touches ``os.environ``."""
    token = _SESSION_KEY.set(session_key)
    try:
        yield
    finally:
        _SESSION_KEY.reset(token)


def bound_session_key() -> str:
    """The route key bound in THIS context, ``""`` when none is: no ``os.environ`` fallback, so a
    thread that inherited no context never borrows another session's key."""
    value = _SESSION_KEY.get()
    return "" if value is _UNSET else value


def source_route_metadata(source: Any, metadata: dict | None) -> dict | None:
    """Keep inbound route anchors for durable deliveries after the source is gone."""
    anchors = {key: str(value) for key in ("scope_id", "parent_chat_id")
               if (value := getattr(source, key, None))}
    return {**(metadata or {}), **anchors} if anchors else metadata


def set_session_vars(
    platform: str = "", source: str = "", chat_id: str = "", chat_type: str = "",
    chat_name: str = "", thread_id: str = "", user_id: str = "", user_id_alt: str = "",
    user_name: str = "", scope_id: str = "", session_key: str = "", session_id: str = "",
    message_id: str = "", profile: str = "", cwd: str = "", async_delivery: bool = True,
    ui_session_id: str = "", cron_session: Any = _UNSET, parent_chat_id: str = "",
    session_history_delivery: str | None = None, actor_id: str | None = None, actor_name: str | None = None,
    turn_event: Any = None, sender_role: str = "", sender_id: str | None = None, turn_origin: str = "",
    shared_session: bool = False,
) -> list:
    """Set all session context variables and return reset tokens.  Call
    ``clear_session_vars(tokens)`` in a ``finally``; not nestable, clearing resets every var
    to ``""`` rather than restoring prior values (tokens are accepted only for API compat).

    ``session_history_delivery`` declares whether the bound chat id is one the client can address again:
    ``"1"`` (audited producers — explicit session-id header, native API sessions, /v1/runs) or
    ``""`` / omitted (default-deny, #98619).  ``None`` leaves the var at ``_UNSET`` ("never
    declared"), which ``session_history_delivery_supported()`` treats as NOT capable — an omitted declaration
    cannot grant wake authority.

    ``sender_role`` / ``sender_id`` bind the turn's trusted sender for tool hooks
    (:func:`turn_sender_hook_kwargs`); ``sender_id`` defaults to ``user_id``.

    ``turn_origin`` binds the turn's trusted origin label (:func:`turn_origin`; "" = no origin known)."""
    from gateway.ingress_identity import clear_trusted_ingress
    from gateway.injected_turn import clear_injected_turn
    clear_trusted_ingress()
    clear_injected_turn(release=False)  # a scope starts; the previous turn's release is clear_session_vars
    engage_session_context()
    values = (
        platform, source, chat_id, chat_type, chat_name, thread_id, user_id, user_id_alt,
        user_name, scope_id, session_key, session_id, ui_session_id, message_id, profile,
        cron_session, parent_chat_id, user_id if actor_id is None else actor_id, user_name if actor_name is None else actor_name,
    )
    tokens = [var.set(value) for var, value in zip(_SESSION_VARS, values)]
    tokens.append(_SESSION_ASYNC_DELIVERY.set(bool(async_delivery)))
    tokens.append(_SESSION_HISTORY_DELIVERY.set(_UNSET if session_history_delivery is None else session_history_delivery))
    tokens.append(_SESSION_TURN_EVENT.set(turn_event))
    holder = _TurnSender(sender_role if sender_role in _SENDER_ROLES else "",
                         str(user_id if sender_id is None else sender_id or ""))
    tokens.append(_TURN_SENDER.set(holder))
    tokens.append(_TURN_ORIGIN.set(str(turn_origin or "")))
    tokens.append(_TURN_CHAT_SHARED.set(bool(shared_session)))
    if session_key:
        _TURN_SENDERS_BY_SESSION.setdefault(session_key, weakref.WeakSet()).add(holder)
    _runtime_cwd("set_session_cwd", cwd)
    return tokens


def clear_session_vars(tokens: list) -> None:
    """Mark session context variables as explicitly cleared (``""``, not ``_UNSET``), so
    ``get_session_env`` returns empty instead of stale ``os.environ`` values.  Async-delivery
    goes back to ``_UNSET``: a cleared context is default-supported, not opted-out.  Wake
    capability goes back to ``_UNSET`` too — but for the opposite reason: a cleared context has
    declared nothing, and an undeclared capability FAILS CLOSED (#98619)."""
    from gateway.ingress_identity import clear_trusted_ingress
    from gateway.injected_turn import clear_injected_turn
    clear_trusted_ingress()
    clear_injected_turn()  # the turn's end: an unclaimed activated receipt goes back to noticed
    for var in _SESSION_VARS:
        var.set("")
    _SESSION_ASYNC_DELIVERY.set(_UNSET)
    _SESSION_HISTORY_DELIVERY.set(_UNSET)
    _SESSION_TURN_EVENT.set(None)
    _TURN_CHAT_SHARED.set(False)
    _TURN_ORIGIN.set(_UNSET)
    _forget_turn_sender()
    _runtime_cwd("clear_session_cwd")


def reset_session_vars() -> None:
    """Reset every session var to ``_UNSET`` ("never bound here") for THIS context.  Call at
    the top of a fresh task *before* it binds: ``create_task`` snapshots the context, so B's
    task inherits A's already-set vars and a subprocess spawned before B binds would read A's
    identity.  ``_SESSION_ASYNC_DELIVERY`` and ``_SESSION_HISTORY_DELIVERY`` (outside ``_VAR_MAP``)
    are reset explicitly too."""
    from gateway.ingress_identity import clear_trusted_ingress
    from gateway.injected_turn import clear_injected_turn
    clear_trusted_ingress()
    clear_injected_turn(release=False)
    for var in _VAR_MAP.values():
        var.set(_UNSET)
    _SESSION_ASYNC_DELIVERY.set(_UNSET)
    _SESSION_HISTORY_DELIVERY.set(_UNSET)
    _SESSION_TURN_EVENT.set(None)
    _TURN_CHAT_SHARED.set(False)
    _TURN_ORIGIN.set(_UNSET)
    _forget_turn_sender()
    _runtime_cwd("clear_session_cwd")


def _bound_session_value(name: str) -> Any:
    """The value of *name*'s ContextVar as this turn sees it, ``_UNSET`` if never bound here. The one
    reader for in-process lookups and child-process env alike, so a script and an approval agree on
    who asked."""
    if name in _ACTOR_VAR_NAMES and getattr(_SESSION_TURN_EVENT.get(), "user_id", None) == "":
        return ""  # another sender's input joined the running turn: it has no single actor any more
    var = _VAR_MAP.get(name)
    return _UNSET if var is None else var.get()


def bound_turn_origin() -> str | None:
    """``MessageEvent.turn_origin`` of the turn this context runs, ``None`` with no turn bound (a
    managed worker, cron, the CLI or a plugin's slash command bind no event)."""
    event = _SESSION_TURN_EVENT.get()
    return event.turn_origin() if event is not None else None


def bound_webhook_delivery_platforms() -> tuple[str, ...] | None:
    """``MessageEvent.webhook_delivery_platforms`` of the turn this context runs, ``None`` with no
    turn bound or for a turn no webhook route produced."""
    event = _SESSION_TURN_EVENT.get()
    reader = getattr(event, "webhook_delivery_platforms", None)
    return reader() if callable(reader) else None


def bound_session_env(name: str) -> str:
    """``get_session_env`` without the ``os.environ`` fallback: ``""`` when THIS context never bound
    *name*, so a caller outside a turn never reads the process's (or another session's) values."""
    value = _bound_session_value(name)
    return "" if value is _UNSET else value


def turn_origin() -> str:
    """The current turn's trusted origin label (see ``_TURN_ORIGIN``), or "" when none is bound here."""
    value = _TURN_ORIGIN.get()
    return value if isinstance(value, str) else ""


def _forget_turn_sender() -> None:
    """Unbind this context's turn sender and drop it from the per-session registry."""
    holder = _TURN_SENDER.get()
    _TURN_SENDER.set(_UNSET)
    if not isinstance(holder, _TurnSender):
        return
    for key, holders in list(_TURN_SENDERS_BY_SESSION.items()):
        holders.discard(holder)
        if not holders:
            _TURN_SENDERS_BY_SESSION.pop(key, None)


def rebind_turn_sender(sender_role: str = "", sender_id: str = "") -> None:
    """A queued follow-up runs as the next turn in this same context: bind its own sender."""
    holder = _TURN_SENDER.get()
    if isinstance(holder, _TurnSender):
        holder.role = sender_role if sender_role in _SENDER_ROLES else ""
        holder.sender_id = str(sender_id or "")


def _downgrade(holder: "_TurnSender") -> None:
    holder.role, holder.sender_id = ("member" if holder.role else ""), ""


def downgrade_turn_sender() -> None:
    """Text of unknown origin joined this context's turn: no id, and "member" in a trusted group."""
    holder = _TURN_SENDER.get()
    if isinstance(holder, _TurnSender):
        _downgrade(holder)


def bind_followup_turn_sender(pending_event: Any, source: Any, interrupted: bool) -> None:
    """A queued follow-up runs as the next turn in this same context. With its own event it gets
    that event's trusted sender; an event-less follow-up of an interrupted turn carries interrupt
    text of unknown origin, so it is downgraded (fail closed); a leftover steer keeps the sender."""
    # The follow-up is another message (or none): the first turn's native proof is not its own.
    from gateway.ingress_identity import clear_trusted_ingress
    clear_trusted_ingress()
    if pending_event is not None:
        rebind_turn_sender(**turn_sender_vars(None, pending_event, source=source))
    elif interrupted:
        downgrade_turn_sender()


def fold_turn_sender(session_key: str, sender: dict[str, str]) -> None:
    """*sender* (``turn_sender_vars`` of a steered/redirected message) was folded into the running
    turn(s) of *session_key*. Fail closed: a turn now carrying another sender's text (different id or
    role, or no id) keeps no id and, in a trusted group, runs as "member" for the rest of the turn."""
    role, sender_id = sender.get("sender_role", ""), sender.get("sender_id", "")
    for holder in list(_TURN_SENDERS_BY_SESSION.get(session_key) or ()):
        if not sender_id or (holder.role, holder.sender_id) != (role, sender_id):
            if role and not holder.role:
                holder.role = "member"
            _downgrade(holder)


def event_has_no_human_sender(event: Any) -> bool:
    """True for a turn the gateway made itself: ``internal`` (a wake after a background job, a notice, a resume), a
    heartbeat, or a prompt it routes like the chat's own (``_synthetic``: a goal continuation, a loop prompt). It goes to
    the chat it belongs to and is authorized by that chat's source, but no person typed it."""
    return event is not None and (
        getattr(event, "internal", False) is True or getattr(event, "_synthetic", False) is True
        or bool(getattr(event, "_heartbeat_session_id", None)))


def turn_sender_vars(context: Any, event: Any = None, source: Any = None) -> dict[str, str]:
    """``set_session_vars`` kwargs for a gateway turn's trusted sender: the adapter-verified
    ``source.sender_role`` (trusted groups), never message text. Merged senders count as "member"
    with no id; a plugin-authored event has no human sender, so no role and no id. A turn the gateway made itself
    (:func:`event_has_no_human_sender`: a background result, heartbeat, goal or resume) was typed by nobody: the person it
    belongs to stays its route and provenance, never fresh authority, so it counts as "member" too. *source*
    defaults to ``context.source``; *event* to the context's ingress event."""
    from agent.plugin_author import event_plugin_author
    source = source if source is not None else context.source
    event = event if event is not None else getattr(context, "_ingress_event", None)
    role = str(getattr(source, "sender_role", None) or "")
    sender_id = str(source.user_id) if getattr(source, "user_id", None) else ""
    if event is not None and event_plugin_author(event) is not None:
        role = sender_id = ""
    elif event is not None and (getattr(event, "_mixed_senders", False) or event_has_no_human_sender(event)):
        role, sender_id = ("member" if role else ""), ""
    return {"sender_role": role, "sender_id": sender_id}


def turn_chat_is_shared() -> bool:
    """Whether the bound turn's chat is one session all its participants share (``SessionSource.shared_session``)."""
    return _TURN_CHAT_SHARED.get() is True


def turn_sender_unknown() -> bool:
    """Whether a turn is bound here that no verified person is asking in: mixed senders, or an automatic wake."""
    holder = _TURN_SENDER.get()
    return isinstance(holder, _TurnSender) and not holder.sender_id


def turn_requester_id() -> str | None:
    """The id of the one person whose request the bound turn is, for crediting what it creates: the turn's CURRENT
    trusted sender, never its opener. ``""`` when it has no single known requester; ``None`` when no gateway turn is
    bound here at all (CLI, a process-env session), where callers keep their own rule."""
    holder = _TURN_SENDER.get()
    return holder.sender_id if isinstance(holder, _TurnSender) else None


def turn_is_automatic_wake() -> bool:
    """Whether the turn bound here is an automatic wake and nothing else: no plugin or bot wrote it, and no text was
    folded into it since."""
    from agent.plugin_author import event_plugin_author
    event = _SESSION_TURN_EVENT.get()
    # ``_input_joined`` must be there and False: an event that cannot say so proves nothing.
    return (getattr(event, "internal", False) is True and getattr(event, "_input_joined", None) is False
            and getattr(event, "_mixed_senders", False) is not True
            and getattr(event, "user_id", None) != "" and event_plugin_author(event) is None
            and not (getattr(event, "metadata", None) or {}).get("turn_author"))


def turn_sender_changed(source: Any) -> bool:
    """Whether the turn bound in THIS context no longer runs as *source*'s person: another sender's text, or text
    of unknown origin, lowered it. With no turn bound here nothing vouches for the person, so True."""
    holder = _TURN_SENDER.get()
    if not isinstance(holder, _TurnSender) or not holder.sender_id:
        return True  # an empty id equals another empty id, and vouches for nobody
    return (holder.role, holder.sender_id) != (
        str(getattr(source, "sender_role", None) or ""), str(getattr(source, "user_id", None) or ""))


def turn_sender_hook_kwargs() -> dict[str, str]:
    """``{"sender_role", "sender_id"}`` of the turn bound in THIS context, for tool hooks: the
    adapter-verified role ("owner"/"member", "" outside a trusted group or when unknown) and the
    sender id from the transport. Both "" when no gateway turn is bound (CLI, cron)."""
    holder = _TURN_SENDER.get()
    if not isinstance(holder, _TurnSender):
        return {"sender_role": "", "sender_id": ""}
    return {"sender_role": holder.role, "sender_id": holder.sender_id}


def get_session_env(name: str, default: str = "") -> str:
    """Read a session var by legacy ``HERMES_SESSION_*`` name; drop-in for os.getenv.  The
    ContextVar wins if ever set here (even to ``""``); else ``os.environ``; else *default*."""
    if (value := _bound_session_value(name)) is not _UNSET:
        return value
    return os.getenv(name, default)


# Surfaces that are not a human chat channel (gateway binds HERMES_SESSION_PLATFORM, CLI/TUI/
# desktop bind HERMES_SESSION_SOURCE, so both are consulted).  Default-deny: an unrecognized
# identity counts as messaging.  Mirrors LOCAL_SESSION_SOURCE_IDS in apps/desktop session-source.ts.
NON_MESSAGING_SESSION_SURFACES = frozenset({
    "", "api_server", "cli", "codex", "desktop", "gateway", "kanban", "local",
    "msgraph_webhook", "tool", "tui", "webhook",
})


def session_is_messaging_surface() -> bool:
    """Whether this turn is delivered over a human messaging channel (checks
    ``HERMES_PLATFORM``, then the session platform, then the session source)."""
    platform = os.getenv("HERMES_PLATFORM") or get_session_env("HERMES_SESSION_PLATFORM", "")
    idents = (platform, get_session_env("HERMES_SESSION_SOURCE", ""))
    idents = (str(v or "").strip().lower() for v in idents)
    return any(ident and ident not in NON_MESSAGING_SESSION_SURFACES for ident in idents)


def declare_stateless_channel() -> None:
    """Declare that this session cannot receive an async background completion.  Unlike
    ``set_session_vars(async_delivery=False)`` this does NOT latch ``_session_context_engaged``
    (flipping the subprocess env bridge), which a one-shot CLI must not do as a side effect.

    See NousResearch/hermes-agent#53027 and #63142.
    """
    _SESSION_ASYNC_DELIVERY.set(False)


def async_delivery_supported() -> bool:
    """Whether the current session can deliver a background completion later.  False for
    stateless channels (:func:`declare_stateless_channel`), Kanban workers
    (``HERMES_KANBAN_TASK``: one-shot subprocesses whose parent disappears after the turn) and
    registered worker processes: a managed worker exits at its turn boundary, so detached work
    it scheduled would be lost (recovered ``unknown``) and its completion queue has no reader."""
    from agent.runtime_session_store import is_worker_process
    if os.environ.get("HERMES_KANBAN_TASK") or is_worker_process():
        return False
    value = _SESSION_ASYNC_DELIVERY.get()
    return True if value is _UNSET else bool(value)


def session_history_delivery_supported() -> bool:
    """Whether this request declares a server-history consumer for detached results.

    Fail closed on omitted bindings; never borrow authority from the environment."""
    return _SESSION_HISTORY_DELIVERY.get() == "1"
