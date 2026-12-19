"""Send-path guard: one undecodable inline image must not fail the whole request."""

import base64
from io import BytesIO

import pytest
from PIL import Image

from agent import redact
from agent.message_sanitization import (
    _UNDECODABLE_IMAGE_NOTE, _looks_like_corrupt_image_rejection, _looks_like_image_content_rejection,
    replace_undecodable_images,
)


def _real_png() -> bytes:
    out = BytesIO()
    Image.new("RGB", (16, 16), (200, 100, 50)).save(out, format="PNG")
    return out.getvalue()


PNG = "data:image/png;base64," + base64.b64encode(_real_png()).decode("ascii")
_GOOD_B64 = PNG.split(",", 1)[1]

BAD_URLS = {
    # a real image signature followed by something else, and a real image cut short (Vex review, PR #79)
    "header_only": "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"not an image").decode("ascii"),
    "truncated": "data:image/png;base64," + base64.b64encode(_real_png()[:len(_real_png()) // 2]).decode("ascii"),
    "html_saved_as_jpeg": "data:image/jpeg;base64," + base64.b64encode(b"<!DOCTYPE html><html>404</html>").decode("ascii"),
    "svg": "data:image/svg+xml;base64," + base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'/>").decode("ascii"),
    "empty_data": "data:image/png;base64,",
    "damaged_base64": PNG[:60] + "***" + PNG[64:],
    "wrong_media_type": "data:text/html;base64," + _GOOD_B64,
    "empty_url": "",
}


@pytest.mark.parametrize("name", sorted(BAD_URLS))
def test_a_bad_inline_image_becomes_a_note_and_the_good_one_stays(name):
    good = {"type": "image_url", "image_url": {"url": PNG}}
    text = {"type": "text", "text": "two photos"}
    original_parts = [text, {"type": "image_url", "image_url": {"url": BAD_URLS[name]}}, good]
    messages = [{"role": "tool", "tool_call_id": "c1", "content": original_parts}]

    assert replace_undecodable_images(messages) == 1

    parts = messages[0]["content"]
    assert parts[0] is text
    assert parts[1] == {"type": "text", "text": _UNDECODABLE_IMAGE_NOTE}
    assert parts[2] is good
    # the list the history may share is not rewritten
    assert original_parts[1]["image_url"]["url"] == BAD_URLS[name]
    assert parts is not original_parts


def test_responses_and_anthropic_shapes():
    messages = [
        {"role": "user", "content": [{"type": "input_image", "image_url": BAD_URLS["damaged_base64"]}]},
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "@@@"}}]},
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _GOOD_B64}}]},
    ]
    kept = messages[2]["content"]

    assert replace_undecodable_images(messages) == 2

    assert messages[0]["content"] == [{"type": "input_text", "text": _UNDECODABLE_IMAGE_NOTE}]
    assert messages[1]["content"] == [{"type": "text", "text": _UNDECODABLE_IMAGE_NOTE}]
    assert messages[2]["content"] is kept


def test_multimodal_tool_envelope_gets_a_new_envelope():
    envelope = {"_multimodal": True, "text_summary": "one image",
                "content": [{"type": "text", "text": "loaded"},
                            {"type": "image_url", "image_url": {"url": BAD_URLS["html_saved_as_jpeg"]}}]}
    messages = [{"role": "tool", "tool_call_id": "c1", "content": envelope}]

    assert replace_undecodable_images(messages) == 1

    new = messages[0]["content"]
    assert new is not envelope
    assert new["_multimodal"] is True and new["text_summary"] == "one image"
    assert new["content"][1] == {"type": "text", "text": _UNDECODABLE_IMAGE_NOTE}
    assert envelope["content"][1]["type"] == "image_url"


def test_valid_images_remote_urls_and_plain_text_are_left_alone():
    messages = [
        {"role": "user", "content": "plain"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": PNG}}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]},
        {"role": "user", "content": [{"type": "input_image", "file_id": "file_123"}]},
        {"role": "assistant", "content": None},
    ]
    before = [m["content"] for m in messages]

    assert replace_undecodable_images(messages) == 0
    assert all(m["content"] is b for m, b in zip(messages, before))
    assert replace_undecodable_images(None) == 0


def test_data_too_large_to_validate_is_left_for_the_size_limits(monkeypatch):
    monkeypatch.setattr(redact, "_IMAGE_VALIDATE_MAX_BYTES", 16)
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": PNG}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _GOOD_B64}}]}]

    assert replace_undecodable_images(messages) == 0


def test_without_an_image_decoder_only_definitely_bad_data_becomes_a_note(monkeypatch):
    """With Pillow missing an image-looking payload cannot be verified either way: it is left in
    place (and is not exempt from redaction). Data that is certainly not an image still goes."""
    import sys

    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setattr(redact, "_IMAGE_VERDICTS", {})
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": PNG}},
        {"type": "image_url", "image_url": {"url": BAD_URLS["header_only"]}},
        {"type": "image_url", "image_url": {"url": BAD_URLS["html_saved_as_jpeg"]}},
        {"type": "image_url", "image_url": {"url": BAD_URLS["damaged_base64"]}}]}]

    assert replace_undecodable_images(messages) == 1

    kinds = [part["type"] for part in messages[0]["content"]]
    assert kinds == ["image_url", "image_url", "text", "text"]


def test_the_provider_wording_for_undecodable_base64_is_a_corrupt_image_rejection():
    body = "input_image image_url must be valid base64"
    assert _looks_like_corrupt_image_rejection(body)
    # a damaged payload says nothing about whether the model can see
    assert not _looks_like_image_content_rejection(body)
