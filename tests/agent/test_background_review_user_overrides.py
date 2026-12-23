"""The background review saves the user's decision, never the agent's own overridden refusal.

Without this rule, a review that ran after an agent declined something the user then allowed could
write the refusal into a skill, and the agent would cite its own text against the user next time.
"""

from __future__ import annotations

import pytest

from agent import background_review


@pytest.mark.parametrize("name", ["_SKILL_REVIEW_PROMPT", "_COMBINED_REVIEW_PROMPT"])
def test_every_skill_review_carries_the_override_rule(name):
    prompt = getattr(background_review, name)
    do_not_capture = prompt[prompt.index("Do NOT capture"):]
    rule = do_not_capture[do_not_capture.index("Your own refusals and overridden limits"):].split("\n\n")[0]

    assert "NEVER save your refusal" in rule
    assert "in a skill or in memory" in rule
    assert "Save the user's decision instead" in rule


def test_an_override_does_not_loosen_guards_or_operator_rules():
    rule = background_review._DO_NOT_CAPTURE_BLOCK.split("Your own refusals and overridden limits")[1].split("\n\n")[0]

    assert "with its scope" in rule
    assert "approval steps, system guards and rules set by the operator stay as they are" in rule
