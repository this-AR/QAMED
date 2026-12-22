"""
QAMed — LLM Service Layer

All Groq LLM interactions: query decomposition,
prompt building, and streaming generation.

Functions accept groq_client and model as explicit parameters so they
are decoupled from Streamlit and can be tested / reused independently.
"""

import logging
import re
from types import SimpleNamespace

from groq import APIConnectionError, InternalServerError, RateLimitError
from openai import OpenAI, OpenAIError

from config import GEMINI_API_KEY, GEMINI_MODEL
from prompts import PROMPT_TEMPLATES, resolve_prompt_version

logger = logging.getLogger(__name__)


# ── Gemini Fallback ───────────────────────────────────────────────────────────
def with_gemini_fallback(groq_client):
    """Wrap the Groq client so requests it can't serve go to Gemini, if a key is set."""
    if not GEMINI_API_KEY:
        return groq_client
    groq = groq_client.with_options(max_retries=1)  # no long waits when there is a backup
    gemini = OpenAI(
        api_key=GEMINI_API_KEY,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        timeout=15,  # it answers in 1-5 s, but a connection sometimes stalls; retry soon
    )

    def create(**kwargs):
        try:
            return groq.chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError, InternalServerError) as exc:
            logger.warning("Groq failed (%s), using %s", type(exc).__name__, GEMINI_MODEL)
            try:
                return gemini.chat.completions.create(**{**kwargs, "model": GEMINI_MODEL})
            except OpenAIError as backup_exc:
                logger.warning("Gemini failed too: %s", backup_exc)
                raise exc  # callers handle Groq's errors

    # shortcut: traces and run history still name the Groq model, pass response.model through if that matters
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


# ── Query Decomposition ──────────────────────────────────────────────────────
def extract_subquestions(groq_client, model: str, query: str) -> list[str]:
    """Break a complex query into focused subquestions via Groq."""
    response = groq_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert medical query decomposer. "
                    "Break complex or multi-part questions into individual, highly focused subquestions (one concept each). "
                    "This is critical for vector database retrieval. "
                    "If a question asks for a definition AND contents/causes/effects, YOU MUST SPLIT THEM into separate questions. "
                    "If the question is a simple definition or single-concept query, return it as a single question — do NOT split it. "
                    "Return only a numbered list. Maximum 3 subquestions. Do not add explanations.\n\n"
                    "Example 1:\n"
                    "Question: what is inguinal canal and its content?\n"
                    "1. What is the inguinal canal?\n"
                    "2. What are the contents of the inguinal canal?\n\n"
                    "Example 2:\n"
                    "Question: symptoms of malaria and how is it treated\n"
                    "1. What are the symptoms of malaria?\n"
                    "2. How is malaria treated?"
                ),
            },
            {
                "role": "user",
                "content": f"Question: {query}\nSubquestions:",
            },
        ],
        temperature=0,
        max_tokens=1024,  # headroom: reasoning models spend tokens before answering
    )

    output = response.choices[0].message.content
    raw = re.findall(r"\d+\.\s*(.+)", output)
    result = [q.strip() for q in raw if q.strip()][:3]  # prompt asks for at most 3; each costs ~3 LLM calls
    return result if result else [query]


# ── Prompt Builder ────────────────────────────────────────────────────────────
def format_context(sources: list[dict]) -> str:
    """Number the sources for the LLM, in list order; the UI shows the same numbers."""
    # The label matters: a section's own text may only say "Contents", not of what
    return "\n".join(
        f"[{i}] ({source.get('chapter')} > {source.get('section')}) " + source["text"].strip().replace("\n", " ")
        for i, source in enumerate(sources, 1)
    )


def build_prompt(subquery: str, sources: list[dict], prompt_version: str) -> tuple[str, str, str]:
    """Build the system and user messages for the generation step.

    Returns: (system_msg, user_msg, resolved_version)
    """
    version = resolve_prompt_version(prompt_version)
    template = PROMPT_TEMPLATES[version]

    system_msg = template["system"]
    user_msg = template["user"].format(
        sources=format_context(sources),
        question=subquery,
    )

    return system_msg, user_msg, version


# ── Streaming Generation ─────────────────────────────────────────────────────
def stream_groq_answer(groq_client, model: str, system_msg: str, user_msg: str):
    """Stream tokens from Groq for the given prompt. Yields token strings."""
    response = groq_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.1,
        top_p=0.9,
        max_tokens=2048,  # headroom: reasoning models spend tokens before answering
        stream=True,
    )

    # gpt-oss sometimes cites as 【1†L1-L4】; hold those back until complete and show [1]
    pending = ""
    for chunk in response:
        pending += chunk.choices[0].delta.content or ""
        if pending and pending.rfind("【") <= pending.rfind("】"):
            yield re.sub(r"【(\d+)[^】]*】", r"[\1]", pending)
            pending = ""
    if pending:
        yield pending
