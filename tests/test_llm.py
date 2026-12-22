"""Streaming output clean-up, using a fake Groq client (no LLM needed)."""
from types import SimpleNamespace

import pytest

from services.llm import stream_groq_answer


@pytest.mark.parametrize("deltas, expected", [
    (["The canal ", "【1", "†L1", "-L4】", " is short【2】."], "The canal [1] is short[2]."),
    (["Plain [1] ", None, "text"], "Plain [1] text"),
    (["cut off 【1†"], "cut off 【1†"),  # stream ended early: nothing is lost
])
def test_model_citations_become_plain_numbers(deltas, expected):
    stream = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=d))]) for d in deltas]
    groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: stream)))
    assert "".join(stream_groq_answer(groq, "m", "s", "u")) == expected
