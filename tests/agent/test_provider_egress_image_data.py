"""Provider-egress redaction must not damage inline image data.

Replays the failure class "input_image image_url must be valid base64": the secret patterns
read chance runs inside image base64 as tokens and rewrite them. Validated image data passes
through; everything around it, and anything that is not a real image, is still redacted.
"""

import base64
import random

import pytest

from agent import redact

TOKEN = "ghp_" + "A" * 40
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff\xe0"


def _image_b64_the_redactor_damages(magic: bytes = JPEG_MAGIC) -> str:
    """Base64 of image-shaped bytes, at the failing run's size, that force redaction alters."""
    for seed in range(60):
        rnd = random.Random(seed)
        body = base64.b64encode(magic + bytes(rnd.getrandbits(8) for _ in range(175_000))).decode("ascii")
        if redact.redact_sensitive_text(body, force=True) != body:
            return body
    pytest.fail("no seed produced image data the redactor alters; the replay no longer bites")


@pytest.fixture(scope="module")
def damaged_b64() -> str:
    return _image_b64_the_redactor_damages()


def test_replay_precondition_plain_redaction_breaks_this_image(damaged_b64):
    url = "data:image/jpeg;base64," + damaged_b64
    broken = redact.redact_sensitive_text(url, force=True)
    assert broken != url
    assert not redact.is_raster_image_data_url(broken)


@pytest.mark.parametrize("shape", ["chat_image_url", "responses_input_image", "anthropic_source"])
def test_valid_image_data_reaches_the_provider_unchanged(damaged_b64, shape):
    url = "data:image/jpeg;base64," + damaged_b64
    part = {
        "chat_image_url": {"type": "image_url", "image_url": {"url": url}},
        "responses_input_image": {"type": "input_image", "image_url": url},
        "anthropic_source": {
            "type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": damaged_b64}},
    }[shape]
    source = [{"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "see image"}, part]}]

    assert redact.redact_provider_payload(source) is source


def test_valid_image_inside_a_multimodal_tool_envelope_is_unchanged(damaged_b64):
    url = "data:image/jpeg;base64," + damaged_b64
    envelope = {"_multimodal": True, "text_summary": "one image",
                "content": [{"type": "text", "text": "loaded"}, {"type": "image_url", "image_url": {"url": url}}]}
    source = [{"role": "tool", "tool_call_id": "c1", "content": envelope}]

    assert redact.redact_provider_payload(source) is source


def test_text_secrets_next_to_an_image_are_still_redacted(damaged_b64):
    url = "data:image/jpeg;base64," + damaged_b64
    source = [
        {"role": "user", "content": [
            {"type": "text", "text": f"TOKEN={TOKEN}"},
            {"type": "image_url", "image_url": {"url": url, "detail": f"key {TOKEN}"}, "caption": f"TOKEN={TOKEN}"},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": {
            "_multimodal": True, "text_summary": f"TOKEN={TOKEN}",
            "content": [{"type": "image_url", "image_url": {"url": url}}]}},
        {"role": "tool", "tool_call_id": "c2", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": f"image/jpeg {TOKEN}", "data": damaged_b64}}]},
    ]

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
    # the source is never mutated
    assert source[0]["content"][0]["text"].endswith(TOKEN)


@pytest.mark.parametrize("url", [
    # a secret wearing an image label: not base64 at all
    "data:image/png;base64," + TOKEN,
    # strict base64, but of text rather than image bytes
    "data:image/png;base64," + base64.b64encode(b"<html>" + b"not an image " * 40).decode("ascii") ,
    # an SVG is text and can carry anything
    "data:image/svg+xml;base64," + base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>").decode("ascii"),
    # image bytes followed by a line break and a secret: not strict base64
    "data:image/png;base64," + base64.b64encode(PNG_MAGIC + b"\x00" * 64).decode("ascii") + "\nTOKEN=" + TOKEN,
    # not a data URL
    "https://user:" + TOKEN + "@example.com/a.png",
])
def test_anything_that_is_not_validated_image_data_gets_the_normal_redaction(url):
    part = {"type": "image_url", "image_url": {"url": url}}

    result = redact.redact_provider_payload([{"role": "user", "content": [part]}])

    assert result[0]["content"][0]["image_url"]["url"] == redact.redact_sensitive_text(url, force=True)
    assert TOKEN not in result[0]["content"][0]["image_url"]["url"]


def test_image_data_outside_an_image_part_is_not_exempt(damaged_b64):
    url = "data:image/jpeg;base64," + damaged_b64
    source = [{"role": "tool", "tool_call_id": "c1", "content": url},
              {"role": "user", "content": [{"type": "text", "text": url}]}]

    result = redact.redact_provider_payload(source)

    expected = redact.redact_sensitive_text(url, force=True)
    assert result[0]["content"] == expected
    assert result[1]["content"][0]["text"] == expected


@pytest.mark.parametrize("data,ok", [
    (base64.b64encode(PNG_MAGIC + b"\x00" * 32).decode("ascii"), True),
    (base64.b64encode(JPEG_MAGIC + b"\x00" * 32).decode("ascii"), True),
    (base64.b64encode(b"GIF89a" + b"\x00" * 32).decode("ascii"), True),
    (base64.b64encode(b"RIFF\x00\x00\x00\x00WEBPVP8 ").decode("ascii"), True),
    ("", False),
    (None, False),
    ("not base64 !!", False),
    (base64.b64encode(PNG_MAGIC + b"\x00" * 32).decode("ascii")[:-3], False),
    (base64.b64encode(b"<svg></svg>").decode("ascii"), False),
    (base64.b64encode(b"plain text").decode("ascii"), False),
])
def test_is_raster_image_base64(data, ok):
    assert redact.is_raster_image_base64(data) is ok
