"""Send an approval request to the requester's one-to-one chat instead of the group the turn runs in.

The group gets one neutral line, and only after the private message went out. Any doubt about the private delivery
raises: ``approval.gateway_wait`` then drops the request and the step is blocked."""

from __future__ import annotations

import logging
import time
from typing import Any

from approval import shared_chat

logger = logging.getLogger(__name__)


def send_private_request(runner: Any, private: shared_chat.PrivateRequest, approval_data: dict, *,
                         background: bool = False) -> None:
    from approval.gate import note_private_shown, private_request, restrict_gateway_approval_card_to_deny
    from gateway.run import _approval_send_outcome, _interim_metadata, _redact_approval_command
    from gateway.platforms.base_exec_approval import ea_default_reason_text, send_cannot_prove_whole
    from gateway.run_turn_runner import _renders_exec_approval_buttons

    ctx, request_id = runner._ctx, approval_data.get("request_id")
    adapter = ctx._status_adapter
    if private_request(ctx.session_key or "", request_id) != private:
        raise RuntimeError("the approval request is no longer waiting")
    if shared_chat._platform_of(ctx.source) != private.platform:
        raise RuntimeError("a private approval request must stay on the turn's platform")
    command = _redact_approval_command(approval_data.get("command", ""))
    description = _redact_approval_command(approval_data.get("description")) or ea_default_reason_text()
    metadata = _interim_metadata({"is_approval_prompt": True})
    buttons = _renders_exec_approval_buttons(type(adapter))
    with shared_chat.shown_window(shared_chat.private_timeout_s()):
        if buttons:
            coro = adapter.send_exec_approval(
                chat_id=private.chat_id, command=command, session_key=ctx.session_key or "", description=description,
                metadata=metadata, request_id=request_id, allow_permanent=False, allow_session=False,
                smart_denied=bool(approval_data.get("smart_denied")))
        else:
            text = shared_chat.private_text(command, description, request_id, getattr(adapter, "typed_command_prefix", "/"))
            if send_cannot_prove_whole(adapter, private.chat_id, text):
                raise RuntimeError("the private approval request does not fit and would be cut")
            # The message shows the whole command, and its code is known only from it.
            restrict_gateway_approval_card_to_deny(ctx.session_key or "", request_id, restricted=False)
            coro = adapter.send(private.chat_id, text, metadata=metadata)
        future = runner._schedule(coro, "private approval request scheduling error")
    # Typing in the group would go on for as long as the person thinks. A background child's parent turn is over:
    # the group's typing may be a newer turn's.
    if not background:
        adapter.pause_typing_for_chat(ctx._status_chat_id)
    outcome = _approval_send_outcome(future, timeout=15) if future is not None else "failed"
    logger.info("Private approval request send (outcome=%s, request_id=%s)", outcome, request_id)
    if outcome != "sent":
        if not background:
            adapter.resume_typing_for_chat(ctx._status_chat_id)
        raise RuntimeError("the private approval request was not confirmed as delivered")
    result = future.result(timeout=0)
    note_private_shown(ctx.session_key or "", request_id, _reached_at(adapter, private, result))
    message_id = getattr(result, "message_id", None) if buttons else None
    _when_it_ends(runner, private, request_id, command, description, message_id, background)
    if not getattr(runner, "_private_approval_line_sent", False):  # one line per turn, however many steps ask
        runner._private_approval_line_sent = True
        runner._schedule(adapter.send(ctx._status_chat_id, shared_chat.NEUTRAL_LINE,
                                      metadata=_interim_metadata(ctx._status_thread_metadata)),
                         "approval neutral line scheduling error")


def _reached_at(adapter, private: shared_chat.PrivateRequest, result):
    """``() -> when`` the request reached the person, for an answer without its code; None while that is not certain.

    An accepted send is not a delivery. WhatsApp reports deliveries (``message_delivery``): every part of the message must
    have been reported, for the chat with this person, and a send whose parts are not all known never counts. Telegram
    reports none to a bot: there it is the time Telegram's servers had the message. Neither proves that anybody read it."""
    reported = getattr(adapter, "message_delivery", None)
    if reported is None:
        at = time.time() if private.platform == "telegram" else None
        return lambda: at
    raw = getattr(result, "raw_response", None)
    ids = raw.get("all_message_ids") if isinstance(raw, dict) else None

    def when():
        parts = [min((at for chat, at in reported(message_id).items() if private.is_with(chat)), default=None) for message_id in ids or ()]
        return None if not parts or None in parts else max(parts)
    return when


def _when_it_ends(runner, private, request_id, command: str, description: str, card_message_id, background) -> None:
    """Typing in the group resumes. On a timeout the private chat learns that the step did not run. The group learns nothing from here."""
    from approval.gate import register_gateway_settle
    from gateway.run_turn_runner_approval_settle import _edit_card
    adapter = runner._ctx._status_adapter

    async def notify() -> None:
        try:
            if card_message_id and await _edit_card(adapter, private.chat_id, card_message_id,
                                                    shared_chat.EXPIRED_LINE, command, description):
                return
            await adapter.send(private.chat_id, shared_chat.EXPIRED_LINE)
        except Exception:
            logger.debug("private approval expiry notice failed", exc_info=True)

    def settle(reason: str) -> None:
        if not background:
            adapter.resume_typing_for_chat(runner._ctx._status_chat_id)
        if reason == "timeout":
            runner._schedule(notify(), "private approval expiry notice scheduling error")

    if not register_gateway_settle(runner._ctx.session_key or "", request_id, settle):
        settle("resolved")  # answered before the receipt came back: nobody else would resume the typing
