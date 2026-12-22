"""Guardrail verdict handling, using a fake Groq client (no LLM needed)."""
from types import SimpleNamespace

import pytest

from services.guardrails import check_hallucination


def _groq(reply=None, error=None):
    def create(**kwargs):
        if error:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.mark.parametrize("reply, label", [
    ("GROUNDED\nAll claims are in source 1.", "GROUNDED"),
    ("**HALLUCINATED**\nThe aorta is not mentioned.", "HALLUCINATED"),
    ("", "UNVERIFIED"),    # reasoning used up the whole token budget
    (None, "UNVERIFIED"),
    ("I am not sure.", "UNVERIFIED"),
])
def test_verdict_from_reply(reply, label):
    result = check_hallucination("The kidney filters blood.", "[1] The kidney filters blood.", _groq(reply), "m")
    assert result.label == label
    assert result.is_grounded == (label == "GROUNDED")


def test_failed_check_is_not_grounded():
    """A Groq error (e.g. 429) must not pass as grounded."""
    result = check_hallucination("The kidney filters blood.", "[1] x", _groq(error=RuntimeError("429")), "m")
    assert result.label == "UNVERIFIED" and not result.is_grounded


def test_empty_answer_is_not_grounded():
    assert not check_hallucination(" ", "[1] x", _groq("GROUNDED"), "m").is_grounded
