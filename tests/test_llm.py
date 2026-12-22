"""Streaming output clean-up, and the Gemini backup, using fake clients (no LLM needed)."""
from types import SimpleNamespace

import groq
import httpx
import pytest
from openai import OpenAIError

from services import llm
from services.llm import stream_groq_answer


@pytest.mark.parametrize("deltas, expected", [
    (["The canal ", "【1", "†L1", "-L4】", " is short【2】."], "The canal [1] is short[2]."),
    (["Plain [1] ", None, "text"], "Plain [1] text"),
    (["cut off 【1†"], "cut off 【1†"),  # stream ended early: nothing is lost
])
def test_model_citations_become_plain_numbers(deltas, expected):
    stream = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=d))]) for d in deltas]
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: stream)))
    assert "".join(stream_groq_answer(client, "m", "s", "u")) == expected


def _clients(monkeypatch, groq_error, gemini_error=None):
    """Groq that raises groq_error, wrapped with a fake Gemini; returns (client, models Gemini was asked for)."""
    asked = []

    def client(error, reply):
        def create(**kw):
            if reply:
                asked.append(kw["model"])
            if error:
                raise error
            return reply
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        fake.with_options = lambda **kw: fake
        return fake

    monkeypatch.setattr(llm, "GEMINI_API_KEY", "key")
    monkeypatch.setattr(llm, "OpenAI", lambda **kw: client(gemini_error, "from gemini"))
    return llm.with_gemini_fallback(client(groq_error, None)), asked


def _status_error(cls, status):
    return cls("no", response=httpx.Response(status, request=httpx.Request("POST", "http://x")), body=None)


def test_gemini_answers_when_groq_is_over_its_limit(monkeypatch):
    client, asked = _clients(monkeypatch, _status_error(groq.RateLimitError, 429))
    assert client.chat.completions.create(model="gpt-oss", messages=[]) == "from gemini"
    assert asked == [llm.GEMINI_MODEL]


def test_callers_see_groqs_error_when_both_fail(monkeypatch):
    client, _ = _clients(monkeypatch, _status_error(groq.RateLimitError, 429), OpenAIError("down"))
    with pytest.raises(groq.RateLimitError):
        client.chat.completions.create(model="gpt-oss", messages=[])


def test_a_bad_request_is_not_hidden_by_the_backup(monkeypatch):
    client, asked = _clients(monkeypatch, _status_error(groq.BadRequestError, 400))
    with pytest.raises(groq.BadRequestError):
        client.chat.completions.create(model="gpt-oss", messages=[])
    assert not asked


def test_without_a_gemini_key_groq_is_used_directly(monkeypatch):
    monkeypatch.setattr(llm, "GEMINI_API_KEY", None)
    groq_client = object()
    assert llm.with_gemini_fallback(groq_client) is groq_client
