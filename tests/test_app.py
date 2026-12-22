"""Runs the real app.py with fake models and services (no network)."""
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import services.cache
import services.guardrails
import services.llm
import services.observability
import services.retrieval
import ui.components
from services.guardrails import GuardrailResult

SOURCE = {"text": "The canal is 4 cm long.", "chapter": "Groin", "section": "Inguinal Canal", "book_pages": [49]}


@pytest.fixture
def calls(monkeypatch):
    """Fake services. Set calls["sources"] or calls["labels"] to steer a run."""
    calls = {"sources": [SOURCE], "labels": ["GROUNDED"], "answers": 0, "cache_reads": 0, "stored": [], "ratings": []}

    def stream(*args):
        calls["answers"] += 1
        yield f"Answer {calls['answers']} [1]"

    def check_cache(*args):
        calls["cache_reads"] += 1

    vectorstore = SimpleNamespace(client=None, embeddings=None)
    monkeypatch.setattr(services.retrieval, "load_models_and_clients", lambda: (None, vectorstore, None, None, None, None))
    monkeypatch.setattr(services.retrieval, "retrieve", lambda *a: ([], calls["sources"]))
    monkeypatch.setattr(services.llm, "with_gemini_fallback", lambda client: client)
    monkeypatch.setattr(services.llm, "extract_subquestions", lambda client, model, q: [q])
    monkeypatch.setattr(services.llm, "stream_groq_answer", stream)
    monkeypatch.setattr(services.guardrails, "check_hallucination", lambda *a: GuardrailResult(calls["labels"].pop(0), "why"))
    monkeypatch.setattr(services.cache, "check_cache", check_cache)
    monkeypatch.setattr(services.cache, "store_in_cache", lambda **kw: calls["stored"].append(kw))
    monkeypatch.setattr(ui.components, "save_rating", lambda *a: calls["ratings"].append(a))
    monkeypatch.setattr(services.observability, "_tracer_instance", services.observability.NoOpTracer())
    monkeypatch.setattr("config.RAGAS_SAMPLE_RATE", 0.0)
    return calls


def _ask(ab_testing=False):
    import streamlit as st
    st.cache_resource.clear()
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.text_input[0].set_value("How long is the inguinal canal?")
    if ab_testing:
        at.checkbox[1].check()
    at.button[0].click().run()
    assert not at.exception
    return at


def _text(at):
    return [e.value for kind in (at.markdown, at.info, at.warning, at.caption) for e in kind if "Completed in" not in e.value]


def test_answer_shows_numbered_sources_and_survives_rerun(calls):
    at = _ask()
    live = _text(at)
    assert "Answer 1 [1]" in live and any("**[1] Groin › Inguinal Canal** (p. 49)" in t for t in live)
    assert "**[1] Groin › Inguinal Canal**" in calls["stored"][0]["sources_text"]

    next(b for b in at.button if b.label == "Submit").click().run()
    assert not at.exception
    assert set(live) <= set(_text(at))
    assert calls["answers"] == 1  # redrawn without calling the LLM again
    assert calls["ratings"] == [(None, "How long is the inguinal canal?", "Answer 1 [1]", 7, None)]


def test_uncovered_question_gets_no_answer(calls):
    calls["sources"] = []
    at = _ask()
    assert any("covered in the textbook" in i.value for i in at.info)
    assert calls["answers"] == 0 and not calls["stored"]
    at.run()  # redraw
    assert not at.exception and any("covered in the textbook" in i.value for i in at.info)


def test_hallucinated_answer_is_replaced_and_not_cached_if_it_fails_again(calls):
    calls["labels"] = ["HALLUCINATED", "HALLUCINATED"]
    text = _text(_ask())
    assert "Answer 2 [1]" in text and "Answer 1 [1]" not in text
    assert not calls["stored"]


def test_unverified_answer_is_flagged_without_a_retry(calls):
    calls["labels"] = ["UNVERIFIED"]
    at = _ask()
    assert any("Not verified" in w.value for w in at.warning)
    assert calls["answers"] == 1 and not calls["stored"]


def test_ab_run_skips_the_cache(calls):
    at = _ask(ab_testing=True)
    assert calls["cache_reads"] == 0 and calls["answers"] == 2 and not calls["stored"]
    at.run()
    assert not at.exception
