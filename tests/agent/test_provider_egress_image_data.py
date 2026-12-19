"""Provider-egress redaction must not damage inline image data.

Replays the failure class "input_image image_url must be valid base64": the secret patterns
read chance runs inside image base64 as tokens and rewrite them. The data of an image part in
a provider message's content passes through as opaque media when it fully decodes as an image;
everything around it, anything that does not decode, and image-shaped dictionaries anywhere
else in the payload are still redacted.
"""

import base64
import copy
import random
from io import BytesIO

import pytest
from PIL import Image

from agent import redact

TOKEN = "ghp_" + "A" * 40
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _noise_png(seed: int, side: int = 240) -> bytes:
    """A real PNG of random pixels (about 170 KB: noise does not compress)."""
    rnd = random.Random(seed)
    image = Image.frombytes("RGB", (side, side), bytes(rnd.getrandbits(8) for _ in range(side * side * 3)))
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _real_image_b64_the_redactor_damages() -> str:
    """Base64 of a real image, near the failing run's size, that force redaction alters."""
    for seed in range(60):
        body = base64.b64encode(_noise_png(seed)).decode("ascii")
        if redact.redact_sensitive_text(body, force=True) != body:
            return body
    pytest.fail("no seed produced a real image the redactor alters; the replay no longer bites")


@pytest.fixture(scope="module")
def damaged_b64() -> str:
    return _real_image_b64_the_redactor_damages()


@pytest.fixture(scope="module")
def url(damaged_b64) -> str:
    return "data:image/png;base64," + damaged_b64


def _parts(url: str, b64: str) -> dict:
    return {
        "chat_image_url": {"type": "image_url", "image_url": {"url": url}},
        "responses_input_image": {"type": "input_image", "image_url": url},
        "anthropic_source": {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
    }


def test_replay_precondition_plain_redaction_breaks_this_image(url):
    broken = redact.redact_sensitive_text(url, force=True)
    assert broken != url
    assert not redact.is_raster_image_data_url(broken)


@pytest.mark.parametrize("shape", ["chat_image_url", "responses_input_image", "anthropic_source"])
def test_valid_image_data_in_message_content_reaches_the_provider_unchanged(url, damaged_b64, shape):
    part = _parts(url, damaged_b64)[shape]
    source = [{"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "see image"}, part]}]

    assert redact.redact_provider_payload(source) is source


def test_valid_image_inside_a_multimodal_tool_envelope_is_unchanged(url):
    envelope = {"_multimodal": True, "text_summary": "one image",
                "content": [{"type": "text", "text": "loaded"}, {"type": "image_url", "image_url": {"url": url}}]}
    source = [{"role": "tool", "tool_call_id": "c1", "content": envelope}]

    assert redact.redact_provider_payload(source) is source


def test_auxiliary_request_kwargs_keep_the_image_and_redact_their_other_fields(url):
    image = {"type": "image_url", "image_url": {"url": url}}
    kwargs = {"model": "m", "metadata": {"note": f"TOKEN={TOKEN}"},
              "messages": [{"role": "user", "content": [{"type": "text", "text": f"TOKEN={TOKEN}"}, image]}]}

    result = redact.redact_provider_payload(kwargs)

    assert result["messages"][0]["content"][1] is image
    assert TOKEN not in result["messages"][0]["content"][0]["text"]
    assert TOKEN not in result["metadata"]["note"]
    assert kwargs["metadata"]["note"].endswith(TOKEN)


def test_text_secrets_next_to_an_image_are_still_redacted(url, damaged_b64):
    source = [
        {"role": "user", "content": [
            {"type": "text", "text": f"TOKEN={TOKEN}"},
            {"type": "image_url", "image_url": {"url": url, "detail": f"key {TOKEN}"}, "caption": f"TOKEN={TOKEN}"},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": {
            "_multimodal": True, "text_summary": f"TOKEN={TOKEN}",
            "content": [{"type": "image_url", "image_url": {"url": url}}]}},
        {"role": "tool", "tool_call_id": "c2", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": f"image/png {TOKEN}", "data": damaged_b64}}]},
    ]
    history = copy.deepcopy(source)

    result = redact.redact_provider_payload(source)

    user_parts = result[0]["content"]
    assert TOKEN not in user_parts[0]["text"]
    assert TOKEN not in user_parts[1]["image_url"]["detail"]
    assert TOKEN not in user_parts[1]["caption"]
    assert user_parts[1]["image_url"]["url"] == url
    assert TOKEN not in result[1]["content"]["text_summary"]
    assert result[1]["content"]["content"][0]["image_url"]["url"] == url
    assert TOKEN not in result[2]["content"][0]["source"]["media_type"]
    assert result[2]["content"][0]["source"]["data"] == damaged_b64
    # the source (what history holds) is never mutated
    assert source == history


def _header_only_fake() -> str:
    return "data:image/png;base64," + base64.b64encode(PNG_MAGIC + b"not an image " * 40).decode("ascii")


def _truncated_real_image() -> str:
    return "data:image/png;base64," + base64.b64encode(_noise_png(1, side=32)[:-200]).decode("ascii")


@pytest.mark.parametrize("bad_url", [
    # a secret wearing an image label: not base64 at all
    "data:image/png;base64," + TOKEN,
    # strict base64, but of text rather than image bytes
    "data:image/png;base64," + base64.b64encode(b"<html>" + b"not an image " * 40).decode("ascii"),
    # a real image signature followed by something else (Vex review, PR #79)
    _header_only_fake(),
    # a real image cut short
    _truncated_real_image(),
    # an SVG is text and can carry anything
    "data:image/svg+xml;base64," + base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>").decode("ascii"),
    # image bytes followed by a line break and a secret: not strict base64
    "data:image/png;base64," + base64.b64encode(_noise_png(2, side=8)).decode("ascii") + "\nTOKEN=" + TOKEN,
    # not a data URL
    "https://user:" + TOKEN + "@example.com/a.png",
])
def test_anything_that_does_not_fully_decode_as_an_image_gets_the_normal_redaction(bad_url):
    part = {"type": "image_url", "image_url": {"url": bad_url}}

    result = redact.redact_provider_payload([{"role": "user", "content": [part]}])

    assert result[0]["content"][0]["image_url"]["url"] == redact.redact_sensitive_text(bad_url, force=True)
    assert TOKEN not in result[0]["content"][0]["image_url"]["url"]
    assert not redact.is_raster_image_data_url(bad_url)


@pytest.mark.parametrize("shape", ["chat_image_url", "responses_input_image", "anthropic_source"])
def test_image_shaped_dictionaries_outside_message_content_are_not_exempt(url, damaged_b64, shape):
    """The exemption is positional: a part of a message's content. The same dictionary as a
    tool result's JSON value, in tool-call arguments, as a message field, in a non-message list
    item or in another request field is redacted like any string."""
    part = _parts(url, damaged_b64)[shape]
    expected = redact._redact_plain(part)
    assert expected != part  # the image data in it IS altered by plain redaction
    payload = {
        "messages": [
            {"role": "tool", "tool_call_id": "c1", "content": {"result": part}},
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "x", "attachment": part}]},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c3", "function": {"arguments": part}}]},
            {"role": "user", "content": "plain", "extra": part},
            {"role": "user", "content": [[part]]},
            {"not_a_message": True, "content": [part]},
        ],
        "tools": [part],
        "extra_body": {"content": [part]},
    }

    result = redact.redact_provider_payload(payload)

    m = result["messages"]
    assert m[0]["content"]["result"] == expected
    assert m[1]["content"][0]["attachment"] == expected
    assert m[2]["tool_calls"][0]["function"]["arguments"] == expected
    assert m[3]["extra"] == expected
    assert m[4]["content"][0][0] == expected
    assert m[5]["content"][0] == expected
    assert result["tools"][0] == expected
    assert result["extra_body"]["content"][0] == expected
    # a bare top-level part, or a dict that merely has a messages key next to a role, is plain too
    assert redact.redact_provider_payload(part) == expected
    assert redact.redact_provider_payload({"role": "user", "messages": [], "content": [part]})["content"][0] == expected


def test_image_data_in_an_ordinary_string_is_not_exempt(url):
    source = [{"role": "tool", "tool_call_id": "c1", "content": url},
              {"role": "user", "content": [{"type": "text", "text": url}]}]

    result = redact.redact_provider_payload(source)

    expected = redact.redact_sensitive_text(url, force=True)
    assert result[0]["content"] == expected
    assert result[1]["content"][0]["text"] == expected


def _b64_image(fmt: str, cut: bool = False) -> str:
    """A small real image; *cut* keeps only its first half (the pixel data is incomplete)."""
    out = BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(out, format=fmt)
    data = out.getvalue()
    return base64.b64encode(data[:len(data) // 2] if cut else data).decode("ascii")


@pytest.mark.parametrize("data,ok", [
    (_b64_image("PNG"), True),
    (_b64_image("JPEG"), True),
    (_b64_image("GIF"), True),
    (_b64_image("WEBP"), True),
    ("", False),
    (None, False),
    ("not base64 !!", False),
    (_b64_image("PNG", cut=True), False),
    (base64.b64encode(PNG_MAGIC + b"\x00" * 64).decode("ascii"), False),
    (base64.b64encode(b"<svg></svg>").decode("ascii"), False),
    (base64.b64encode(b"plain text").decode("ascii"), False),
])
def test_is_raster_image_base64_needs_a_full_decode(data, ok):
    assert redact.is_raster_image_base64(data) is ok


def test_verdicts_are_cached_by_content_and_the_cache_is_bounded(monkeypatch):
    calls = []
    real = redact._decodes_as_raster_image
    monkeypatch.setattr(redact, "_decodes_as_raster_image", lambda raw: (calls.append(1), real(raw))[1])
    monkeypatch.setattr(redact, "_IMAGE_VERDICTS", {})
    monkeypatch.setattr(redact, "_IMAGE_VERDICT_CACHE_MAX", 4)
    good = _b64_image("PNG")

    assert redact.is_raster_image_base64(good) is True
    assert redact.is_raster_image_base64(good) is True
    assert len(calls) == 1
    for n in range(10):
        redact.is_raster_image_base64(base64.b64encode(b"filler %d" % n).decode("ascii"))
    assert len(redact._IMAGE_VERDICTS) == 4


def test_without_an_image_decoder_nothing_is_exempt(monkeypatch, url):
    """Fail closed (Vex review, PR #79 round 2): with Pillow missing, a signature alone is never a
    yes, so neither a real image nor a signature followed by something else passes unread."""
    import sys

    monkeypatch.setitem(sys.modules, "PIL", None)  # ``from PIL import Image`` now raises ImportError
    monkeypatch.setattr(redact, "_IMAGE_VERDICTS", {})
    fake = _header_only_fake()

    assert redact.raster_image_verdict(fake.split(",", 1)[1]) is None
    assert redact.raster_image_verdict(url.split(",", 1)[1]) is None
    assert redact.is_raster_image_data_url(fake) is False
    assert redact.is_raster_image_data_url(url) is False
    for candidate in (fake, url):
        part = {"type": "image_url", "image_url": {"url": candidate}}
        result = redact.redact_provider_payload([{"role": "user", "content": [part]}])
        assert result[0]["content"][0]["image_url"]["url"] == redact.redact_sensitive_text(candidate, force=True)


def test_data_too_large_to_validate_is_not_exempt(monkeypatch):
    monkeypatch.setattr(redact, "_IMAGE_VALIDATE_MAX_BYTES", 16)
    assert redact.is_raster_image_base64(_b64_image("PNG")) is False
